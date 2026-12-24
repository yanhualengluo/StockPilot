"""Freeze unseen, stage-balanced task families. Training uses only the train SKU partition."""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

from ..rl.credit import seed_for
from ..rl.environment import Task, Trace, encode, execute, parse
from ..synthesis.export import digest, lines, task_data, write
from ..synthesis.graph import family, synthesize
from ..synthesis.quality import check, document
from ..synthesis.world import Controls

SEEDS = (1801, 2903, 4007)
MODES = ("direct", "progressive", "ambiguous", "recovery")


def scenario(split, index, v, mode):
    seed = seed_for("inventory-study-20261219", split, v, index)
    rng = random.Random(seed)
    spec = Controls(
        variant=mode,
        missing=rng.randint(1, 2 if v == 1 else 3) if mode in MODES[1:3] else 0,
        timeouts=rng.randint(1, 2) if mode == "recovery" else 0,
        checks=rng.choice((0, 0, 1, 2)) if v > 1 else 0,
        branches=rng.choice((2, 2, 3, 4)) if v > 2 else 2,
        phrasing=rng.choice(("business", "concise", "urgent")),
        change=rng.choice(("stock", "correction", "delay", "policy")),
        distractions=rng.randint(0, 3),
    )
    if v == 4 and spec.change == "delay" and spec.branches == 4:
        # With one delayed route only three of the four sources remain eligible.
        spec = spec.model_copy(update={"branches": 3})
    return Task(split, v, seed, index, encode(spec.model_dump()))


def normalized(t):
    # Match the system prompt's tool-first schema. Keep actual tool arguments intact.
    actions = []
    for raw in t.actions:
        item = parse(raw)
        tool = item.pop("tool")
        action = {"tool": tool, **item}
        actions.append(json.dumps(action, ensure_ascii=False, separators=(",", ":")))
    new = execute(t.task, actions)
    if new.observations != t.observations:
        raise ValueError("Normalization changed the execution")
    return new


def reachable(task):
    for attempt in range(128):
        current = (
            task
            if not attempt
            else Task(task.split, task.version, seed_for(task.seed, attempt), task.index, task.spec)
        )
        try:
            return synthesize(current, guided=False)
        except ValueError as exc:
            if "Infeasible" not in str(exc) and "Unreachable" not in str(exc):
                raise
    raise ValueError(f"No reachable scenario {task}")


def build(dest, release, n):
    if n % 16 or n < 16:
        raise ValueError("Use complete strata")
    dest.mkdir(parents=True, exist_ok=False)
    seen = set()
    products = {}

    def register(row):
        k = row["family"]
        doc = document(row)
        if (
            k in seen
            or doc in seen
            or products.setdefault(row["sku"], row["task"]["split"]) != row["task"]["split"]
        ):
            raise ValueError("Overlapping inventory family or product")
        seen.update([k, doc])

    for split, num in (("dev", 64), ("eval", 128)):
        rows = []
        for v in range(1, 5):
            for i in range(num // 4):
                # Rotate protocols relative to the inventory's index % 4 gap rule.
                mode = MODES[(i + i // 4) % 4]
                row = reachable(scenario(split, i, v, mode))
                register(row)
                rows.append(task_data(row))
        write(dest / (split + ".jsonl"), rows)
    manifest = json.loads((release / "manifest.json").read_text())
    for file in ("experts.jsonl", "grpo.jsonl"):
        if digest(release / file) != manifest["files"][file]:
            raise ValueError("Upstream release drift")
    allowed = {r["id"]: r for r in lines(release / "grpo.jsonl")}
    originals = []
    for raw in lines(release / "experts.jsonl"):
        t = normalized(Trace.load(raw))
        if t.task.split != "train" or not check(allowed[t.task.key], t)["hard_pass"]:
            raise ValueError("Invalid upstream demonstration")
        originals.append(asdict(t))
    write(dest / "upstream.jsonl", originals)

    def train():
        for i in range(n):
            v = (1, 2, 1, 3, 2, 4, 1, 2, 1, 3, 2, 4, 1, 2, 3, 4)[i % 16]
            task = scenario("train", i // 16 * 4 + i % 4, v, MODES[seed_for("mode", i) % 4])
            # Deterministic solver distillation, no held-out references.
            task = Task(
                task.split, task.version, seed_for(task.seed, i), seed_for("gap", i) % 10000000, task.spec
            )
            row = reachable(task)
            task = Task(**row["task"])
            register(row)
            t = normalized(Trace.load(row["reference"]))
            if family(task) != row["family"] or not check(row, t)["hard_pass"]:
                raise ValueError("Failed training replay")
            yield asdict(t)

    write(dest / "train.jsonl", train())
    files = {f.name: digest(f) for f in dest.glob("*.jsonl")}
    study = {
        "files": files,
        "upstream": digest(release / "manifest.json"),
        "seeds": list(SEEDS),
        "baselines": ["base", "v7"],
        "train": n,
        "dev": 64,
        "eval": 128,
        "budget": 64,
        "criterion": {
            "min_mean_difference": 0.05,
            "every_seed_positive": True,
            "paired_stage_bootstrap": 10000,
            "lower_quantile": 0.025,
        },
    }
    (dest / "design.json").write_text(encode(study))
    print(encode(study))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("release", type=Path)
    p.add_argument("--n", type=int, default=3072)
    args = p.parse_args()
    build(args.output, args.release, args.n)
