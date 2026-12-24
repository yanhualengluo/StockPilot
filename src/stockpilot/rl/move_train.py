"""Supervised edits, snapshot-local policy gradients and terminal group updates for MovePolicy."""

import copy
import random
from dataclasses import dataclass

import numpy as np
import torch

from .environment import Environment, Trace, parse
from .moves import Moves, options
from .rewards import plan_efficiency, verify
from .routing import K


@dataclass
class Example:
    env: Environment
    moves: Moves

    def __post_init__(self):
        if self.env.task.split != "train" or self.env.task.spec:
            raise ValueError("Edits require a built-in training scenario")

    def demonstration(self):
        """Training teacher only. Least-cost feasible single edit, prefer KEEP and shorter moves on ties."""
        e, m = self.env, self.moves
        q = m.quantities
        draft = parse(m.raw)
        # No conserving action can repair an incorrect inventory report or total.
        if (
            draft["available"] != e.destination.available
            or draft["shortage"] != e.destination.shortage
            or q[0].sum() != draft["shortage"]
        ):
            return 0
        nonzero = (q > 0).sum(1)
        multi = "efficiency" in e.contract.rewards
        valid = (q <= [e.capacity(w) for w in m.sources]).all(1) & (
            (nonzero > 1) if multi else (nonzero == 1)
        )
        if not valid.any():
            return 0
        score = abs(q - q[0]).sum(1)
        if multi:
            prices = [e.state.stocks[w].days + e.state.stocks[w].freight for w in m.sources]
            score += (q @ prices) * (2 * q[0].sum() + 1)
        return int(np.where(valid, score, np.iinfo(score.dtype).max).argmin())

    def local(self, index):
        # Only the sampled action is graded. The optimal allocation never enters policy features.
        branch = copy.copy(self.env)
        branch.state = self.env.snapshot()
        raw = self.moves.action(index)
        obs = branch.step(raw)
        if "event" in obs or obs.get("error") in ("inventory_calculation_mismatch", "plan_total_mismatch"):
            return None
        if not obs.get("plan_accepted"):
            return 0.0, 0.0
        if "efficiency" not in branch.contract.rewards:
            return 1.0, 0.0
        efficiency = plan_efficiency(branch, parse(raw)["allocations"])
        return float(efficiency >= branch.contract.min_efficiency), 0.0


def snapshots(traces):
    examples = []
    for t in traces:
        if t.task.split != "train" or t.task.spec:
            raise ValueError("Only unmodified train rollouts can supply proposals")
        t.replay()
        e = Environment(t.task)
        prefix = Trace(t.task, [], [])
        for raw, obs in zip(t.actions, t.observations, strict=True):
            m = options(prefix, raw, e.target, e.deadline, e.contract.constraints)
            if m:
                fork = copy.copy(e)
                fork.state = e.snapshot()
                examples.append(Example(fork, m))
            e.step(raw)
            prefix.actions.append(raw)
            prefix.observations.append(obs)
    if not examples:
        raise ValueError("No proposed allocation")
    return examples


def update(opt, losses):
    if not losses:
        return 0.0
    loss = torch.stack(losses).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite policy loss")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    parameters = [p for group in opt.param_groups for p in group["params"]]
    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    opt.step()
    return loss.item()


def group_advantage(outcomes, costs):
    if len(outcomes) != K:
        raise ValueError("Incomplete comparison group")
    rewards = torch.as_tensor(outcomes, dtype=torch.float32)
    # Do not amplify pennies of price variation into the same gradient as task failure.
    aux = torch.as_tensor(costs, dtype=torch.float32)
    return (rewards - rewards.mean()) / (rewards.std() + 1e-6) + (aux - aux.mean())


def relative_loss(logp, ref, choices, advantages, beta):
    # One fresh on-policy step. d ratio = d log pi at ratio = 1.
    kl = (logp.exp() * (logp - ref)).sum()
    return -(advantages * logp[choices]).mean() + beta * kl


def practice(model, examples, seed, *, rl=False, epochs=12, batch=16, lr=0.005, beta=0.01):
    """Fit on the same sampled prefixes. RL draws fresh actions on each visit."""
    if not examples or min(epochs, batch) < 1:
        raise ValueError("Missing training budget")
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    if rl:
        with torch.no_grad():
            targets = [model.log_probs(x.moves) for x in examples]
    else:
        targets = [x.demonstration() for x in examples]
    ids = list(range(len(examples)))
    stats = {"updates": 0, "draws": 0, "mixed": 0, "reward_sum": 0.0, "loss_sum": 0.0}
    for _ in range(epochs):
        rng.shuffle(ids)
        for start in range(0, len(ids), batch):
            losses = []
            for index in ids[start : start + batch]:
                example = examples[index]
                logp = model.log_probs(example.moves)
                if not rl:
                    losses.append(-logp[targets[index]])
                    continue
                selected = torch.multinomial(logp.detach().exp(), K, replacement=True, generator=generator)
                feedback = [example.local(i) for i in selected.tolist()]
                stats["draws"] += K
                if any(x is None for x in feedback):
                    continue
                outcomes, savings = zip(*feedback)
                stats["reward_sum"] += sum(outcomes)
                if min(outcomes) < max(outcomes):
                    stats["mixed"] += 1
                adv = group_advantage(outcomes, savings)
                loss = relative_loss(logp, targets[index], selected, adv, beta)
                losses.append(loss)
            stats["loss_sum"] += update(opt, losses)
            stats["updates"] += int(bool(losses))
    return stats


def terminal_step(model, reference, opt, episodes, beta=0.01, *, outcome_only=False):
    """One on-policy update after complete environment execution for every group."""
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

    losses, stats = [], {"groups": 0, "mixed": 0, "decisions": 0, "successes": 0}
    for start in range(0, len(episodes), K):
        group = episodes[start : start + K]
        if len(group) != K or len({episode.trace.task for episode in group}) != 1:
            raise ValueError("Terminal updates require K trajectories of the same task")
        if group[0].trace.task.split != "train" or group[0].trace.task.spec:
            raise ValueError("Terminal updates require training tasks")
        cases = [verify(row.trace.replay()) for row in group]
        # A rejected tool call carries an operating cost, subordinate to completing the order.
        values = [float(c.success) for c in cases]
        costs = [0.0] * K if outcome_only else [-0.1 * c.rejections / c.calls for c in cases]
        stats["successes"] += sum(c.success for c in cases)
        stats["groups"] += 1
        if max(values) == min(values) and max(costs) == min(costs):
            continue
        stats["mixed"] += int(max(values) > min(values))
        r = torch.tensor(values)[:, None]
        adv, _ = compute_grpo_outcome_advantage(r, torch.ones_like(r), np.zeros(K, dtype=int))
        adv = adv.flatten() + torch.tensor(costs) - np.mean(costs).item()
        for row, a in zip(group, adv, strict=True):
            for m, choice, old in row.decisions:
                logp = model.log_probs(m)
                if abs(logp[choice].item() - old) > 1e-5:
                    raise ValueError("Stale rollout policy")
                with torch.no_grad():
                    ref = reference.log_probs(m)
                losses.append(relative_loss(logp, ref, choice, a, beta))
                stats["decisions"] += 1
    stats["loss"] = update(opt, losses)
    return stats


def correction_targets(episodes):
    """Supervised controls get the very same proposed actions and observed histories as RL."""
    result = []
    for episode in episodes:
        t = episode.trace
        if t.task.split != "train":
            raise ValueError("Cannot train on held-out decisions")
        e = Environment(t.task)
        decisions = {turn: (raw, index) for turn, raw, index, _ in episode.proposals}
        prefix = Trace(t.task, [], [])
        for turn, (raw, obs) in enumerate(zip(t.actions, t.observations, strict=True)):
            if turn in decisions:
                proposal, index = decisions[turn]
                m = options(prefix, proposal, e.target, e.deadline, e.contract.constraints)
                if m is None or m.action(index) != raw:
                    raise ValueError("Execution was not the recorded policy action")
                result.append((m, Example(e, m).demonstration()))
            if e.step(raw) != obs:
                raise ValueError("Tool response drift")
            prefix.actions.append(raw)
            prefix.observations.append(obs)
    return result


def observe(example, index):
    """Real one-step feedback. No optimal allocation, correct action or reference price."""
    branch = copy.copy(example.env)
    branch.state = example.env.snapshot()
    action = example.moves.action(index)
    obs = branch.step(action)
    if "event" in obs or obs.get("error") in ("inventory_calculation_mismatch", "plan_total_mismatch"):
        return None
    if not obs.get("plan_accepted"):
        return 0.0, 0.0
    if "efficiency" not in branch.contract.rewards:
        return 1.0, 0.0
    rows = parse(action)["allocations"]
    quote = sum(q * (branch.state.stocks[w].days + branch.state.stocks[w].freight) for w, q in rows.items())
    return 1.0, quote / sum(rows.values())


def fit_values(model, examples, seed, *, exploration=0.5, epochs=12, batch=16, lr=0.01, audit=None):
    """Stratified contextual bandit. The predictive loss is only on observed actions.

    KEEP receives one independent execution, the remaining draws mix conditional policy
    and uniform exploration. These off-policy samples never enter the GRPO estimator.
    """
    if not examples or not 0 < exploration <= 1 or min(epochs, batch) < 1:
        raise ValueError("Invalid exploration budget")
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    ids = list(range(len(examples)))
    stats = {"draws": 0, "updates": 0, "mixed": 0, "distinct": 0, "excluded": 0, "loss": 0.0}
    for epoch in range(epochs):
        rng.shuffle(ids)
        for start in range(0, len(ids), batch):
            losses = []
            for k in ids[start : start + batch]:
                ex = examples[k]
                with torch.no_grad():
                    edits = model.log_probs(ex.moves)[1:].softmax(0)
                    probs = (1 - exploration) * edits + exploration / len(edits)
                    draws = torch.multinomial(probs, K - 1, replacement=True, generator=generator).tolist()
                selected = [0] + [i + 1 for i in draws]
                feedback = [observe(ex, i) for i in selected]
                stats["draws"] += K
                stats["distinct"] += len(set(selected))
                if audit:
                    audit(
                        {
                            "task": ex.env.task.key,
                            "turn": ex.env.state.turn,
                            "epoch": epoch,
                            "choices": selected,
                            "conditional_p": [1.0, *probs[draws].tolist()],
                            "feedback": feedback,
                        }
                    )
                if any(x is None for x in feedback):
                    stats["excluded"] += 1
                    continue
                accepted, price = torch.tensor(feedback).T
                stats["mixed"] += int(accepted.min() != accepted.max())
                approval, quotes = model.predict(ex.moves)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(approval[selected], accepted)
                priced = price > 0
                if priced.any():
                    loss += torch.nn.functional.smooth_l1_loss(quotes[selected][priced], price[priced])
                losses.append(loss)
            stats["loss"] += update(opt, losses)
            stats["updates"] += int(bool(losses))
    return stats
