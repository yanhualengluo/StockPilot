"""A feedback row is one training capability slice, or a replayable training rollout."""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt

from ..rl.credit import seed_for
from ..rl.environment import Task, Trace, encode, parse, scenario_task
from ..rl.rewards import verify
from .graph import combinations, signature, synthesize, variant
from .quality import check, critical_steps
from .world import Controls


def arithmetic_features(stock):
    """Subtractions are performed on the destination warehouse's pre-action state."""

    def borrows(a, b):
        return (a % 10 < b % 10, a % 100 < b % 100)

    balance = stock.safety - stock.available
    return (
        *borrows(stock.on_hand, stock.reserved),
        *borrows(stock.safety, stock.available),
        *borrows(balance, stock.incoming),
        balance <= stock.incoming,
        stock.shortage % 10 in (0, 1, 9),
    )


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    stage: int = Field(ge=1, le=4)
    trials: PositiveInt
    success: float = Field(ge=0, le=1)
    errors: dict[str, NonNegativeInt] = {}
    coverage: NonNegativeInt = 0
    cost: float = Field(0, ge=0)
    gain: float = Field(0, ge=-1, le=1)
    chain: list[str] = []
    scenario: dict = {}
    arithmetic: tuple[bool, ...] = ()
    split: str = Field("train", pattern="^(train|dev)$")


def from_trace(trace, cost=0):
    if trace.task.split != "train":
        raise ValueError("Feedback cannot include held-out trajectories")
    env = trace.replay()
    verdict = verify(env)
    errors = Counter()
    if not verdict.success:
        row = synthesize(trace.task, guided=False)
        ranked = critical_steps(check(row, trace))
        if ranked:
            errors[ranked[0][1]] += 1
        errors.update(verdict.violations)
        errors.update(set(env.state.errors))
        if not env.world and any(
            a.get("tool") in ("plan", "finish") and a.get("shortage") != env.destination.shortage
            for a in map(parse, trace.actions)
        ):
            errors["inventory_calculation_mismatch"] = 1
    return Feedback(
        stage=trace.task.version,
        trials=1,
        success=float(verdict.success),
        cost=cost,
        coverage=1,
        chain=signature(trace),
        errors=dict(errors),
        scenario=env.world.controls.model_dump() if env.world else {},
        arithmetic=arithmetic_features(env.destination) if not env.world else (),
    )


def read_feedback(paths):
    for path in paths:
        if path.is_dir() and (path / "state.json").exists():
            state = json.loads((path / "state.json").read_text())
            for directory in state["ledger"]:
                folder = Path(directory)
                report = json.loads((folder / "decision.json").read_text())
                admitted_on_dev = report["accepted"] and report.get("selection_split") == "dev"
                # Train scouts are sampled before adaptation. Only accepted changes enter
                # the learner's ability trend. Never consume the benchmark slices.
                for name in ("scout", "monitor"):
                    if name not in report["jobs"] or (name == "monitor" and not admitted_on_dev):
                        continue
                    traces = folder / name / "traces.jsonl"
                    with traces.open() as source:
                        n = sum(1 for _ in source)
                    per_trace = report["jobs"][name]["generated_tokens"] / max(n, 1)
                    for item in read_feedback([traces]):
                        yield item.model_copy(update={"cost": per_trace})
                if admitted_on_dev and "trial" in report:
                    before = report["trial"]["before"]["new_success"]
                    after = report.get("final_dev", report["trial"]["after"])["new_success"]
                    yield Feedback(
                        stage=report["stage"],
                        trials=report["jobs"]["dev-parent"]["tasks"],
                        success=after,
                        gain=after - before,
                        split="dev",
                    )
            continue
        if path.is_dir():
            path = path / "feedback.jsonl"
        with path.open() as source:
            for line in source:
                row = json.loads(line)
                if "actions" in row:
                    yield from_trace(Trace.load(row))
                else:
                    yield Feedback.model_validate(row)


class Curriculum:
    def __init__(self, feedback):
        self.coverage = Counter()
        self.history = defaultdict(list)
        self.errors = defaultdict(Counter)
        self.features = defaultdict(Counter)
        self.patterns = defaultdict(Counter)
        self.arithmetic = defaultdict(Counter)
        self.slices = defaultdict(lambda: [0.0, 0])
        self.rates, self.weights = {}, {}
        for entry in feedback:
            v = entry.stage
            self.history[v].append(entry)
            self.errors[v].update(entry.errors)
            if (
                entry.split == "train"
                and entry.arithmetic
                and entry.errors.get("inventory_calculation_mismatch")
            ):
                self.arithmetic[v][entry.arithmetic] += entry.errors["inventory_calculation_mismatch"]
            self.coverage.update(combinations(entry.chain) if entry.chain else [])
            if entry.scenario:
                controls = Controls.model_validate(entry.scenario)
                bucket = self.slices[(v, controls.variant, controls.checks, controls.branches)]
                bucket[0] += entry.trials * entry.success
                bucket[1] += entry.trials
            if entry.success < 1:
                if entry.scenario:
                    for label, count in entry.errors.items():
                        self.patterns[v, label][controls] += count
                for name in (
                    "change",
                    "variant",
                    "checks",
                    "branches",
                    "distractions",
                    "missing",
                    "timeouts",
                ):
                    if name in entry.scenario:
                        self.features[v][(name, entry.scenario[name])] += entry.trials * (1 - entry.success)
        for v in range(1, 5):
            rows = self.history[v]
            n = sum(r.trials for r in rows)
            successes = sum(r.success * r.trials for r in rows)
            rate = self.rates[v] = (successes + 1) / (n + 2)
            gain = sum(r.gain * r.trials for r in rows) / max(n, 1)
            cost = sum(r.cost for r in rows) / max(1, n)
            deficit = (1 - rate) * (2 + sum(self.errors[v].values()) / max(1, n))
            novelty = 1 / math.sqrt(1 + sum(r.coverage for r in rows))
            self.weights[v] = (0.08 + deficit + 0.4 * novelty + max(-gain, 0) + 0.25 * max(gain, 0)) / (
                1 + 0.08 * math.log1p(cost)
            )

    def report(self):
        return {
            str(v): {
                "pass_estimate": self.rates[v],
                "weight": self.weights[v],
                "errors": dict(self.errors[v]),
                "factors": [[key, value, count] for (key, value), count in self.features[v].most_common()],
            }
            for v in range(1, 5)
        }

    def draw(self, cfg, rng, v, mode, use_feedback):
        errors = self.errors[v] if use_feedback else Counter()
        level = self.rates[v] if use_feedback else 0.5
        focus = rng.choices(list(errors), list(errors.values()))[0] if sum(errors.values()) else ""
        # Learn joint factors (including previously unseen failure clusters), not just marginals.
        patterns = self.patterns[v, focus]
        pattern = rng.choices(list(patterns), list(patterns.values()))[0] if patterns else None

        def select(key, options, preferred=None):
            weights = []
            for i, item in enumerate(options):
                count = self.features[v][(key, item)] if use_feedback else 0
                ability = 1 if len(options) == 1 else 1 - abs(i / (len(options) - 1) - level) * 0.75
                coupled = 5 if pattern and getattr(pattern, key) == item else 1
                weights.append((1 + math.log1p(count)) * coupled * (6 if item == preferred else 1) * ability)
            return rng.choices(options, weights)[0]

        def bounds(key, minimum=0, maximum=10):
            lo, hi = getattr(cfg, key)
            return list(range(max(minimum, lo), min(maximum, hi) + 1))

        recovery = focus in ("recovery", "stale", "timeout", "stale_revision")
        omission = focus in ("omission", "missing_information", "evidence")
        if mode is None:
            mode = select(
                "variant", cfg.variants, "recovery" if recovery else "progressive" if omission else None
            )
        missing = bounds("missing", 1, 2 if v == 1 else 3) if mode in ("progressive", "ambiguous") else [0]
        branches = bounds("branches", 2, 4) if v >= 3 else [2]
        checks = bounds("checks") if v > 1 else [0]
        if not missing or not branches:
            raise ValueError("Inapplicable range")
        kind = next((x for x in cfg.changes if x in focus), None)
        emphasis = "none"
        if recovery:
            emphasis = "revision"
        elif omission:
            emphasis = "evidence" if focus == "evidence" else "clarify"
        elif v > 1 and focus in ("arguments", "constraint", "constraints"):
            emphasis = "capacity"
        p = Controls(
            variant=mode,
            missing=select("missing", missing, 2 if omission else None),
            checks=select("checks", checks, 2 if focus in ("workflow", "planning") else None),
            branches=select("branches", branches, 3 if focus == "efficiency" else None),
            distractions=select(
                "distractions", bounds("distractions"), 3 if focus in ("tool", "wrong_tool") else None
            ),
            change=select("change", cfg.changes, kind),
            emphasis=emphasis,
            timeouts=select("timeouts", [1, 2], 2 if recovery else None) if mode == "recovery" else 0,
            phrasing="urgent" if recovery else "concise" if omission else rng.choice(["business", "concise"]),
        )
        return p, focus


def eligible(row, cfg):
    for name in ("lengths", "tools", "depth", "events", "branches", "checks", "missing", "distractions"):
        lo, hi = getattr(cfg, name)
        feature = {"lengths": "length", "checks": "constraints"}.get(name, name)
        if not lo <= row["features"][feature] <= hi:
            return False
    return True


def planner_priority(row, errors, arithmetic=None):
    """Prefer worlds exposing the current policy's measured failure modes."""
    trace = Trace.load(row["reference"])
    env = trace.replay()
    d = env.destination
    features_seen = arithmetic or Counter()
    routes = [w for w in env.state.stocks if w != env.target]
    tight = sum(q == env.capacity(w) for w, q in env.state.plan.items())
    features = {
        "insufficient_capacity": tight / max(1, len(env.state.plan)),
        "deadline_exceeded": float(any(env.state.stocks[w].days > env.deadline for w in routes)),
        "inventory_calculation_mismatch": (
            features_seen[arithmetic_features(d)] / max(features_seen.values()) if features_seen else 0.0
        ),
        "limit_exceeded": float(any(e.kind == "policy" for e in env.events)),
        "recovery": float(any(e.turn == 4 for e in env.events)),
        "stale_revision": float(any(e.turn == 4 for e in env.events)),
    }
    weights = {k: value * math.log1p(errors[k]) for k, value in features.items() if errors[k] and value}
    return sum(weights.values()), max(weights, key=weights.get, default="")


def plan(cfg, feedback, previous=()):
    planner = cfg.protocol == "planner"
    native = {"prompt": cfg.prompt, "plan_first": True}
    curriculum = Curriculum(feedback if cfg.adaptive else [])
    seen = set()
    rows = []
    # Reserve held-out product families before any training variants. Never tune these using feedback.
    for split in ("eval", "dev"):
        for i in range(cfg.heldout):
            v = i % 4 + 1
            if planner:
                rows.append(synthesize(scenario_task(native, split, v, cfg.seed, i // 4), guided=False))
                continue
            mode = ("direct", "progressive", "ambiguous", "recovery")[(i // 4 + v - 1) % 4]
            p = Controls(
                variant=mode,
                missing=1 if mode in ("progressive", "ambiguous") else 0,
                checks=(i // 4 + 1) % 3 if v > 1 else 0,
                distractions=2,
                change=("correction", "delay", "stock", "policy")[i // 4 % 4],
                timeouts=1 if mode == "recovery" else 0,
            )
            # V1 uses index % 4 to sample no-shortage inventories. Interleave
            # by a within-stage counter so the stage schedule cannot fix that residue.
            task = Task(split, v, cfg.seed, i // 4 if v == 1 else i, encode(p.model_dump()))
            rows.append(synthesize(task))
    rng = random.Random(seed_for(cfg.seed, cfg.version))
    historical = list(previous)
    for t in historical:
        if (
            t.split != "train"
            or (planner and t != scenario_task(native, "train", t.version, t.seed, t.index))
            or (not planner and not t.spec)
        ):
            raise ValueError("Replay requires the same training protocol")
    rng.shuffle(historical)
    replay = round(cfg.replay * cfg.families)
    explore = max(1, round(cfg.exploration * cfg.families))
    for i in range(cfg.families):
        use_feedback = cfg.adaptive and i >= explore
        pool = "targeted" if use_feedback and feedback else "exploration"
        chosen = None
        if explore <= i < explore + replay:
            while historical:
                t = historical.pop()
                if t.split != "train":
                    raise ValueError("Cannot replay held-out tasks")
                old = synthesize(t)
                if old["family"] not in seen and t.version in cfg.stages and eligible(old, cfg):
                    chosen, pool = ([old], ""), "replay"
                    break
            if chosen is None:
                use_feedback, pool = False, "foundation"
        candidates = []
        versions = cfg.stages
        weights = [curriculum.weights[v] if use_feedback else 1 for v in versions]
        reserve = len(versions) if planner else min(explore, len(versions))
        preferred = versions[i] if i < reserve else rng.choices(versions, weights)[0]
        for attempt in range(100):
            if chosen is not None:
                break
            # Optimise novelty within the chosen capability quota before widening the search.
            v = preferred if attempt < 10 else rng.choices(versions, weights)[0]
            index = i * 101 + attempt
            try:
                if planner:
                    t = scenario_task(native, "train", v, seed_for(cfg.seed, cfg.version), index)
                    focus = ""
                else:
                    controls, focus = curriculum.draw(cfg, rng, v, None, use_feedback)
                    t = Task(
                        "train", v, seed_for(cfg.seed, cfg.version), index, encode(controls.model_dump())
                    )
                group = [synthesize(t, curriculum.coverage, cfg.guided)]
                if cfg.bundle_variants:
                    for mode in cfg.variants:
                        if mode == controls.variant:
                            continue
                        p, _ = curriculum.draw(cfg, rng, v, mode, use_feedback)
                        sibling = variant(t, variant=mode, missing=p.missing, timeouts=p.timeouts)
                        group.append(synthesize(sibling, curriculum.coverage, cfg.guided))
                if group[0]["family"] in seen or not all(eligible(r, cfg) for r in group):
                    continue
                if any(r["goal"] != group[0]["goal"] for r in group):
                    continue
            except ValueError:
                continue
            chain = signature(Trace.load(group[0]["reference"]))
            bonus = fmean(1 / (1 + curriculum.coverage[key]) for key in combinations(chain))
            if planner and use_feedback:
                extra, focus = planner_priority(group[0], curriculum.errors[v], curriculum.arithmetic[v])
                bonus += extra
            candidates.append((bonus, group, focus))
            if len(candidates) == (4 if cfg.guided and use_feedback else 1):
                break
        if chosen is None:
            if not candidates:
                raise ValueError("No solvable family in the requested feature ranges")
            _, group, focus = max(candidates, key=lambda x: x[0])
        else:
            group, focus = chosen
        seen.add(group[0]["family"])
        for row in group:
            v = row["task"]["version"]
            features = row["features"]
            structural = min(1, (features["length"] + features["depth"] + features["distractions"]) / 24)
            p = Controls.model_validate_json(row["task"]["spec"]) if row["task"]["spec"] else Controls()
            wins, count = curriculum.slices[v, p.variant, p.checks, p.branches]
            rate = (wins + 4 * curriculum.rates[v]) / (count + 4)
            row["difficulty"] = round((1 - rate + structural) / 2, 4)
            row["source"] = {"pool": pool, "focus": focus, "guided": cfg.guided}
            curriculum.coverage.update(combinations(signature(Trace.load(row["reference"]))))
            rows.append(row)
    return rows, curriculum.report()
