"""Private verification, expert demonstrations and executable reward revisions."""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from statistics import fmean

from .environment import Environment, Task, Trace, contract, encode, execute, parse

WEIGHTS = {
    "completion": 4,
    "tool": 1,
    "arguments": 1,
    "evidence": 3,
    "constraints": 3,
    "efficiency": 2,
    "recovery": 3,
    "calls": 1,
}
PASS = 0.75


def cost(env, plan):
    rows = env.state.stocks
    return sum(q * (rows[w].days + rows[w].freight) for w, q in plan.items())


def allocation(env, expensive_first=False):
    """Integral min-cost flow for one destination with linear edge costs and per-edge caps."""
    gap = env.destination.shortage
    if env.task.version == 1:
        return {}
    plan = {}
    for w in sorted(env.state.stocks, key=lambda w: cost(env, {w: 1}), reverse=expensive_first):
        qty = min(gap, env.capacity(w))
        if not qty or (env.task.version == 2 and qty < gap):
            continue
        plan[w] = qty
        gap -= qty
        if not gap:
            return plan
    raise ValueError("Infeasible training scenario")


def plan_efficiency(env, plan):
    """Use only on feasible plans in training rewards and frozen verification."""
    return cost(env, allocation(env)) / cost(env, plan)


def planner_action(env):
    task = env.task
    s = env.state
    if s.stale:
        action = {"tool": "replan"}
    elif not s.queried:
        action = {"tool": "query", "sku": env.sku}
    elif task.version > 1 and not s.checked:
        action = {"tool": "policy"}
    elif task.plan_first and s.proposal is None:
        action = {
            "tool": "plan",
            "available": env.destination.available,
            "shortage": env.destination.shortage,
            "allocations": allocation(env),
        }
    elif (plan := s.proposal["allocations"] if s.proposal else allocation(env)).keys() - s.plan.keys():
        source = next(w for w in plan if w not in s.plan)
        action = {"tool": "transfer", "source": source, "qty": plan[source]}
    else:
        d = env.destination
        action = {"tool": "finish", "available": d.available, "shortage": d.shortage}
    return action


def expert(task):
    if task.split != "train":
        raise ValueError("Expert synthesis is training-only")
    if task.spec:
        from ..synthesis.graph import walk

        return walk(task, Counter(), guided=False)[0]
    env = Environment(task)
    trace = Trace(task, [], [])
    while not env.done:
        action = planner_action(env)
        # Predict the tool before its arguments. Sorting keys would train the actor to
        # guess e.g. "qty" before deciding whether to call policy or transfer.
        raw = json.dumps(action, ensure_ascii=False, separators=(",", ":"))
        trace.actions.append(raw)
        trace.observations.append(env.step(raw))
    return trace


def progress(env):
    """Observable workflow progress for the process-reward ablation."""
    s = env.state
    if s.stale:
        return 0.0
    if env.task.version == 1:
        return float(s.queried)
    if env.task.plan_first:
        return (
            s.queried + s.checked + (s.proposal is not None) + sum(s.plan.values()) / env.destination.shortage
        ) / 4
    return (s.queried + s.checked + sum(s.plan.values()) / env.destination.shortage) / 3


@dataclass(frozen=True)
class Judgment:
    terms: dict[str, float]
    violations: tuple[str, ...]
    success: bool
    calls: int
    rejections: int
    recovered: bool | None


def verify(env):
    s, v, d = env.state, env.task.version, env.destination
    submitted = s.answer is not None
    grounded = s.queried and s.answer == {"available": d.available, "shortage": d.shortage}
    feasible = env.feasible()
    recovered = s.recovered and not s.stale and s.checked and s.queried
    efficiency = plan_efficiency(env, s.plan) if v >= 3 and feasible else 0.0
    # Reference judgments are semantic predicates, independent of the current weighted score.
    checks = {"evidence": grounded}
    if env.world:
        checks["protocol"] = env.world.complete(env)
    if v >= 2:
        checks["constraints"] = feasible
    if v >= 3:
        checks["efficiency"] = efficiency >= env.contract.min_efficiency
    if v == 4:
        checks["recovery"] = recovered
    errors = Counter(s.errors)
    calls = max(s.turn, 1)
    # Extra invalid/redundant calls receive no credit, even if the last answer looks plausible.
    counts = Counter(s.calls)
    for event in env.events:
        if event.kind == "timeout" and event.turn <= s.turn:
            counts[s.calls[event.turn - 1]] -= 1
    redundant = sum(max(0, counts[tool] - (s.revision + 1)) for tool in ("query", "policy"))
    checks["tool"] = not (errors["constraint"] or redundant >= 2 or errors["unknown_tool"] >= 2)
    violations = tuple(name for name, ok in checks.items() if not ok)
    terms = {
        "completion": (float(submitted) + progress(env)) / 2,
        "tool": max(0.0, 1 - (errors["unknown_tool"] + errors["workflow"] + redundant) / calls),
        "arguments": 1 - len(s.errors) / calls,
        "evidence": float(grounded),
        "constraints": float(feasible and checks.get("protocol", True) and not errors["constraint"]),
        "efficiency": efficiency,
        "recovery": float(recovered),
        "calls": 1 - (calls - 1) / env.contract.turns,
    }
    return Judgment(
        {k: terms[k] for k in env.contract.rewards},
        violations,
        not violations,
        s.turn,
        len(s.errors),
        recovered and not violations if v == 4 else None,
    )


@dataclass(frozen=True)
class Reward:
    version: int = 1
    scope: int = 1
    penalties: tuple[str, ...] = ()
    outcome_weight: float = 0.0

    @classmethod
    def load(cls, row):
        return cls(row["version"], row["scope"], tuple(row["penalties"]), row["outcome_weight"])

    def score(self, judgment):
        active = set(contract(self.scope).rewards)
        terms = {k: v for k, v in judgment.terms.items() if k in active}
        weighted = (
            sum(WEIGHTS[k] * v for k, v in terms.items()) + self.outcome_weight * judgment.success
        ) / (sum(WEIGHTS[k] for k in terms) + self.outcome_weight)
        for name in judgment.violations:
            if name in self.penalties:
                weighted *= 0.5
        return weighted


FROZEN = Reward(0, 4, ("tool", "evidence", "constraints", "efficiency", "recovery"))


def verified_target(task, candidates):
    if task.split != "train":
        raise ValueError("Cannot distill evaluation examples")
    valid = []
    for trace in candidates:
        if trace.task != task:
            raise ValueError("Target is from another task")
        judgment = verify(trace.replay())
        if judgment.success and not judgment.rejections:
            valid.append((FROZEN.score(judgment), trace))
    return max(valid, key=lambda pair: pair[0])[1] if valid else None


def probes(task):
    """Positive and deliberately broken training-only controls for executable reward changes."""
    good = expert(task)
    actions = good.actions
    answer = parse(actions[-1])
    wrong = encode({**answer, "shortage": answer["shortage"] + 1})

    def failed(prefix, submission):
        # A rejected submission leaves the agent time to repair its proposal.
        env = Environment(task)
        sequence = list(prefix)
        for raw in prefix:
            env.step(raw)
        while not env.done:
            sequence.append(submission)
            env.step(submission)
        return execute(task, sequence)

    cases = [good, failed(actions[:-1], wrong)]
    if task.version >= 2:
        cases.append(failed(actions[:-2], actions[-1]))
    if task.version == 4:
        reset = actions.index(encode({"tool": "replan"}))
        cases.append(failed(actions[:reset], actions[-1]))
    if task.version >= 3:
        # Preserve all evidence and event recovery, changing only the final allocation.
        env = good.replay()
        expensive = allocation(env, expensive_first=True)
        if cost(env, env.state.plan) / cost(env, expensive) < env.contract.min_efficiency:
            prefix = actions[: -1 - len(env.state.plan)]
            if task.plan_first:
                prefix[-1] = encode({**parse(prefix[-1]), "allocations": expensive})
            drafts = [encode({"tool": "transfer", "source": w, "qty": q}) for w, q in expensive.items()]
            cases.append(execute(task, prefix + drafts + actions[-1:]))
    return cases


@dataclass(frozen=True)
class RewardDelta:
    parent: int
    contract: int
    add_terms: tuple[str, ...]
    error_counts: dict
    add_penalties: tuple[str, ...]
    candidate: Reward


def misjudged(rule, case):
    return (rule.score(case) >= PASS) != case.success


def evolve(parent, stage, traces, history, mode):
    """Replay immutable training evidence. Never use dev/eval labels for proposing rules."""
    if any(t.task.split != "train" for t in [*traces, *history]):
        raise ValueError("Held-out evidence in reward development")
    first = traces[0].task
    # Keep reward regression controls independent of a synthesized interaction contract.
    controls = probes(Task(first.split, first.version, first.seed, first.index, plan_first=first.plan_first))
    labels = [verify(t.replay()) for t in traces]
    targets = [verify(t.replay()) for t in controls]
    old = [verify(t.replay()) for t in history]
    # Keep previously correct historical judgments out of proposal construction.
    historical_errors = [j for j in old if misjudged(parent, j)]
    audit = labels + targets + historical_errors
    errors = [j for j in audit if misjudged(parent, j)]
    reasons = Counter(name for j in errors for name in (j.violations or ("false_negative",)))
    report = {
        "audit_size": len(labels),
        "errors": dict(reasons),
        "misjudgment_rate": fmean(misjudged(parent, j) for j in labels),
    }
    if mode == "static" or (mode == "ungated" and parent.version > 1):
        return parent, report
    if mode == "ungated":
        # Single contract expansion, without case-driven repair or an offline gate.
        return (Reward(parent.version + 1, 4) if stage > 1 else parent), report

    additions = tuple(k for k in contract(stage).rewards if k not in contract(parent.scope).rewards)
    if not additions and not errors:
        return parent, report
    expanded = Reward(parent.version + 1, stage, parent.penalties, parent.outcome_weight)
    # Re-check after changing the denominator. A newly applicable component can create
    # additional false positives even on cases that passed under the previous contract.
    failures = [j for j in audit if misjudged(expanded, j)]
    penalties = tuple(sorted({name for j in failures for name in j.violations} - set(parent.penalties)))
    weight = parent.outcome_weight
    for j in failures:
        if j.success:
            # Smallest additional verified-outcome weight that repairs this false negative.
            total = sum(WEIGHTS[k] for k in j.terms) + parent.outcome_weight
            weight = max(
                weight, parent.outcome_weight + total * (PASS - expanded.score(j)) / (1 - PASS) + 1e-6
            )
    candidate = Reward(parent.version + 1, stage, parent.penalties + penalties, weight)
    report["delta"] = asdict(
        RewardDelta(parent.version, stage, additions, dict(reasons), penalties, candidate)
    )
    # Score the same frozen trajectories under both rules. Re-run all state transitions
    # and check observation equality, including the event tape, before trial admission.
    replay = [verify(t.replay()) for t in [*traces, *controls, *history]]
    cases = labels + targets + old
    report["rescore"] = {
        "before": fmean(parent.score(j) for j in cases),
        "after": fmean(candidate.score(j) for j in cases),
        "errors_before": sum(misjudged(parent, j) for j in cases),
        "errors_after": sum(misjudged(candidate, j) for j in cases),
    }
    gates = {
        "replay": replay == cases,
        "targeted": targets[0].success
        and all(not j.success for j in targets[1:])
        and all(not misjudged(candidate, j) for j in targets + errors + failures),
        "regression": all(not misjudged(candidate, j) for j in cases if not misjudged(parent, j)),
        "improvement": bool(additions)
        or report["rescore"]["errors_after"] < report["rescore"]["errors_before"],
    }
    report["gates"] = gates
    return (candidate if all(gates.values()) else None), report
