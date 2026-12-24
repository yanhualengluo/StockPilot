from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from stockpilot.rl.environment import Environment, Trace, encode, execute, parse, scenario_task
from stockpilot.rl.move_rollout import Episode
from stockpilot.rl.move_train import (
    Example,
    correction_targets,
    fit_values,
    group_advantage,
    observe,
    practice,
    snapshots,
    terminal_step,
)
from stockpilot.rl.moves import AllocationPolicy, MovePolicy, ValuePolicy, options
from stockpilot.rl.rewards import expert
from stockpilot.rl.routing import K


def test_every_single_move_is_available_and_conserves_the_proposal():
    task = scenario_task({}, "train", 3, 5, 0)
    demo = expert(task)
    env = Environment(task)
    raw = demo.actions[2]
    prefix = execute(task, demo.actions[:2])
    assert not options(execute(task, demo.actions[:1]), raw, env.target, env.deadline)
    moves = options(prefix, raw, env.target, env.deadline)
    assert moves.action(0) == raw
    q = moves.quantities
    assert len(q) == 1 + sum(q[0]) * (len(q[0]) - 1)
    assert (q >= 0).all() and (q.sum(1) == q[0].sum()).all()
    assert len(np.unique(q, axis=0)) == len(q)
    assert (np.count_nonzero(q[1:] - q[0], axis=1) == 2).all()
    assert not options(execute(task, demo.actions[:3]), raw, env.target, env.deadline)
    for i in range(1, len(q)):
        changed = parse(moves.action(i))
        assert changed["shortage"] == parse(raw)["shortage"]
        assert changed["available"] == parse(raw)["available"]
        assert [changed["allocations"].get(w, 0) for w in moves.sources] == q[i].tolist()
    altered = replace(prefix, task=replace(task, split="eval", index=22))
    other = options(altered, raw, env.target, env.deadline)
    assert torch.equal(moves.features, other.features) and torch.equal(moves.margins, other.margins)
    for invalid in (0, -5, True, 2**90):
        wrong = encode({**parse(raw), "allocations": {moves.sources[0]: invalid}})
        assert options(prefix, wrong, env.target, env.deadline) is None


def test_edit_uses_only_current_public_revision_and_forks_are_independent():
    task = scenario_task({}, "train", 4, 51, 0)
    demo = expert(task)
    first, second = snapshots([demo])
    assert first.env.state.revision == 0 and second.env.state.revision == 1
    change = next(i for i, obs in enumerate(demo.observations) if "event" in obs)
    prefix = execute(task, demo.actions[: change + 1])
    assert options(prefix, first.moves.raw, first.env.target, first.env.deadline) is None
    original = second.env.snapshot()
    assert second.local(0)[0] == 1
    assert second.demonstration() == 0
    assert any(second.local(i)[0] == 0 for i in range(1, len(second.moves.quantities)))
    assert second.env.state == original
    with pytest.raises(ValueError, match="training scenario"):
        Example(Environment(replace(task, split="dev")), second.moves)
    with pytest.raises(ValueError, match="train rollouts"):
        snapshots([replace(demo, task=replace(task, split="eval"))])


def test_group_credit_and_local_policy_gradient_are_real_and_repeatable():
    scores = [0.0, 1.0] * (K // 2)
    advantage = group_advantage(scores, [0.0] * K)
    assert advantage[1] > 0 > advantage[0]
    assert torch.equal(group_advantage([1.0] * K, [0.0] * K), torch.zeros(K))
    with pytest.raises(ValueError):
        group_advantage([], [])
    examples = snapshots([expert(scenario_task({}, "train", 3, 473, i)) for i in range(3)])
    outcomes = []
    for _ in range(2):
        torch.manual_seed(901)
        model = MovePolicy()
        policy = model.log_probs(examples[0].moves).exp().detach()
        assert policy.sum().item() == pytest.approx(1)
        assert policy[0].item() == pytest.approx(0.5)
        assert model.choose(examples[0].moves) == 0
        stats = practice(model, examples, 11, rl=True, epochs=2)
        assert stats["draws"] == 2 * K * len(examples) and stats["mixed"] > 0
        after = model.log_probs(examples[0].moves).exp().detach()
        assert not torch.equal(policy, after)
        outcomes.append(after)
    assert torch.equal(*outcomes)


def test_terminal_verl_update_checks_logp_and_training_partition():
    pytest.importorskip("verl")
    task = scenario_task({}, "train", 3, 501, 0)
    demo = expert(task)
    (x,) = snapshots([demo])
    move = next(i for i in range(1, len(x.moves.quantities)) if x.local(i)[0] == 0)
    bad = execute(task, demo.actions[:2] + [x.moves.action(move)] + ["{}"] * (x.env.contract.turns - 3))
    model = MovePolicy()
    ref = MovePolicy()
    lp = model.log_probs(x.moves).detach()
    rows = []
    for i in range(K):
        idx = move if i % 2 else 0
        row = Episode(bad if idx else demo, decisions=[(x.moves, idx, lp[idx].item())])
        row.proposals.append((2, x.moves.raw, idx, len(lp)))
        rows.append(row)
    assert [j for _, j in correction_targets(rows)] == [0] * K
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    result = terminal_step(model, ref, opt, rows)
    assert result["mixed"] == 1 and result["successes"] == K // 2
    assert model.log_probs(x.moves)[0] > lp[0]
    with pytest.raises(ValueError, match="Stale"):
        terminal_step(model, ref, opt, rows)
    other = Episode(Trace(replace(task, split="dev"), [], []))
    with pytest.raises(ValueError, match="training tasks"):
        terminal_step(model, ref, opt, [other] * K)


def test_paired_resampling_never_counts_seeds_as_more_tasks():
    from training.compare_moves import paired

    equal = np.zeros((6, 4, 10))
    assert paired(equal, 7, 500)["ci95_pp"] == [0.0, 0.0]
    # Identical predictions repeated under multiple training seeds are still one paired task.
    equal[:, 0, 0] = 1
    result = paired(equal, 7, 3000)
    assert result["gain_pp"] == pytest.approx(2.5)
    assert result["ci95_pp"][0] == 0.0
    assert paired(equal, 7, 3000) == result
    with pytest.raises(ValueError):
        paired([], 7)


def test_training_reward_uses_the_same_cost_standard_as_task_verification():
    from stockpilot.rl.rewards import allocation, cost, verify

    task = scenario_task({}, "train", 3, 15, 0)
    demo = expert(task)
    env = Environment(task)
    prefix = execute(task, demo.actions[:2])
    draft = parse(demo.actions[2])
    costly = allocation(env, expensive_first=True)
    assert cost(env, costly) > cost(env, draft["allocations"]) / env.contract.min_efficiency
    suboptimal = encode({**draft, "allocations": costly})
    tr = execute(
        task,
        [
            *prefix.actions,
            suboptimal,
            *[encode({"tool": "transfer", "source": w, "qty": q}) for w, q in costly.items()],
            demo.actions[-1],
        ],
    )
    assert tr.observations[2]["plan_accepted"]
    assert verify(tr.replay()).violations == ("efficiency",)
    (x,) = snapshots([tr])
    assert x.local(0)[0] == 0.0
    assert observe(x, 0) == (1.0, cost(env, costly) / sum(costly.values()))


def test_feedback_only_learns_from_sampled_actions_without_a_teacher(monkeypatch):
    examples = snapshots([expert(scenario_task({}, "train", v, 173, 0)) for v in (2, 3)])
    before = [x.env.snapshot() for x in examples]

    def forbidden(*args, **kwargs):
        pytest.fail("No teacher or optimal allocation is available to the feedback policy")

    monkeypatch.setattr(Example, "demonstration", forbidden)
    monkeypatch.setattr("stockpilot.rl.rewards.allocation", forbidden)
    monkeypatch.setattr("stockpilot.rl.move_train.plan_efficiency", forbidden)
    assert observe(examples[0], 0) == (1.0, 0.0)
    assert observe(examples[1], 0)[1] > 0.0
    assert not examples[0].moves.shipping.any()
    assert examples[1].moves.shipping.min() > 0
    results = []
    for _ in range(2):
        torch.manual_seed(12)
        model = ValuePolicy()
        for x in examples:
            assert model.log_probs(x.moves).unique().numel() == 1 and model.choose(x.moves) == 0
        entries = []
        stats = fit_values(model, examples, 771, epochs=3, audit=entries.append)
        assert stats["draws"] == len(entries) * K == len(examples) * 3 * K
        assert stats["updates"] == 3 and stats["mixed"] > 0 and stats["excluded"] == 0
        assert model.quote.weight.detach().abs().sum() > 0
        for row in entries:
            assert row["choices"][0] == 0 and min(row["choices"][1:]) > 0
            assert row["conditional_p"][0] == 1.0 and min(row["conditional_p"][1:]) > 0
            x = next(item for item in examples if item.env.task.key == row["task"])
            assert row["feedback"] == [observe(x, i) for i in row["choices"]]
        results.append((entries, model.log_probs(examples[1].moves).detach().tolist()))
    assert results[0] == results[1]
    assert before == [x.env.state for x in examples]


def test_disrupted_local_feedback_is_excluded_from_budgeted_updates():
    examples = snapshots([expert(scenario_task({}, "train", 4, 102, i)) for i in range(10)])
    event = next(x for x in examples if x.env.events[0].turn == x.env.state.turn + 1)
    model = ValuePolicy()
    assert observe(event, 0) is None
    stats = fit_values(model, [event], 21, epochs=1)
    assert stats["excluded"] == 1 and stats["updates"] == 0 and stats["draws"] == K
    assert model.choose(event.moves) == 0
    with pytest.raises(ValueError):
        fit_values(model, [event], 21, exploration=0)


def test_p0_identity_and_outcome_only_skip_all_failed_groups(monkeypatch):
    pytest.importorskip("verl")
    task = scenario_task({}, "train", 3, 501, 0)
    demo = expert(task)
    (x,) = snapshots([demo])
    bad_idx = next(i for i in range(1, len(x.moves.quantities)) if x.local(i)[0] == 0)

    def fail(*args, **kwargs):
        pytest.fail("The P0 update cannot consume corrections or local feedback")

    for key in ("demonstration", "local"):
        monkeypatch.setattr(Example, key, fail)
    model, ref = AllocationPolicy(), AllocationPolicy().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.5, weight_decay=0)
    lp = model.log_probs(x.moves).detach()
    assert torch.isfinite(lp).all() and lp.unique().numel() == 1
    assert x.moves.action(model.choose(x.moves)) == demo.actions[2]
    # Alternate a high-rejection incomplete trace with a successful one.
    bad = execute(task, demo.actions[:2] + [x.moves.action(bad_idx)] + ["{}"] * (x.env.contract.turns - 3))
    invalid = Episode(bad, decisions=[(x.moves, bad_idx, lp[bad_idx].item())])
    ok = Episode(demo, decisions=[(x.moves, 0, lp[0].item())])
    skipped = terminal_step(model, ref, opt, [invalid] * K, outcome_only=True)
    assert skipped["decisions"] == 0 and not opt.state
    result = terminal_step(model, ref, opt, [invalid, ok] * (K // 2), outcome_only=True)
    assert result["mixed"] == 1 and result["decisions"] == K
    after = model.log_probs(x.moves)
    assert after[0].item() > after[bad_idx].item() and not torch.equal(lp, after)
    assert torch.equal(lp, ref.log_probs(x.moves))


def test_p0_only_terminal_success_and_no_call_penalty():
    pytest.importorskip("verl")
    task = scenario_task({}, "train", 3, 2, 1)
    demo = expert(task)
    (x,) = snapshots([demo])
    # A malformed additional action is rejected, but both orders ultimately succeed.
    recovered = execute(task, ["{}", *demo.actions])
    model, ref = AllocationPolicy(), AllocationPolicy()
    opt = torch.optim.AdamW(model.parameters())
    lp = model.log_probs(x.moves).detach()
    episodes = [Episode(t, decisions=[(x.moves, 0, lp[0].item())]) for t in [demo, recovered] * (K // 2)]
    result = terminal_step(model, ref, opt, episodes, outcome_only=True)
    assert result["successes"] == K and result["decisions"] == 0 and not opt.state


def test_rehearsal_replaces_slots_without_extra_sampling_or_holdout_data():
    from training.staged import ARMS, BATCH, schedule

    seen = set()
    for stage, tasks in schedule(18, 4):
        assert set(tasks) == set(ARMS)
        assert tasks["rehearsal"] == tasks["governed"]
        assert len(tasks["static"]) == len(tasks["governed"]) == 4 * BATCH
        assert all(t.version == stage and t.split == "train" for t in tasks["static"])
        history = [t for t in tasks["governed"] if t.version < stage]
        assert len(history) == (0 if stage == 2 else 4) and set(history) <= seen
        assert set(tasks["governed"]) - set(history) <= set(tasks["static"])
        seen.update(tasks["governed"])


def test_staged_rejection_preserves_the_whole_optimizer_and_static_arm():
    from copy import deepcopy
    from pathlib import Path

    from stockpilot.rl.__main__ import load_config
    from training.staged import ARMS, choose

    gate = load_config(Path("training/agent.toml"))["gate"]
    learners = {}
    for name in ARMS:
        policy = AllocationPolicy()
        learners[name] = policy, torch.optim.AdamW(policy.parameters())
    proposed = deepcopy(learners)
    for policy, optimizer in proposed.values():
        policy.weights.sum().backward()
        optimizer.step()
    before = {
        "retained_solved": ["t"],
        "slices": {"1": 0.9, "2": 0.9, "3": 0.7},
        "new_success": 0.5,
        "new_reward": 0.7,
        "cumulative_reward": 0.7,
    }
    after = dict(before, retained_solved=[], new_success=0.7, new_reward=0.75)
    scores = {n: after for n in ARMS}
    scores.update({n + "_before": before for n in ARMS})
    decisions = choose(learners, proposed, scores, 3, gate)
    assert not decisions["governed"]["applied"] and not learners["governed"][1].state
    assert not learners["governed"][0].weights.any()
    for name in ("static", "rehearsal"):
        policy, optimizer = learners[name]
        assert policy.weights in optimizer.state and decisions[name]["applied"]
