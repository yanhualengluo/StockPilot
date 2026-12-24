"""Mine planner rollouts for matched, verifiable clean and corrective SFT."""

import argparse
import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from stockpilot.rl.continual import save
from stockpilot.rl.environment import Trace, scenario_task
from stockpilot.rl.rewards import Reward, verify
from stockpilot.synthesis.export import digest, lines, write
from stockpilot.synthesis.graph import synthesize
from stockpilot.synthesis.planner import PROTOCOL, recover, require_task, validate_expert


def mine(rollouts, *, after_reset=False):
    seen = set()
    stats = Counter()
    for row in rollouts:
        failed = Trace.load(row)
        task = failed.task
        require_task(task, "basic")
        if task.split != "train":
            raise ValueError("Cannot mine held-out rollouts")
        stats["rollouts"] += 1
        if verify(failed.replay()).success:
            continue
        stats["failures"] += 1
        if task in seen or not task.plan_first:
            continue
        clean = Trace.load(synthesize(task, guided=False)["reference"])
        reset = after_reset and task.version == 4
        pair = recover(clean, failed, after_reset=reset)
        if pair:
            seen.add(task)
            corrected, i = pair
            stats["recoverable"] += 1
            context = {"failure": row, "index": i, "error": corrected.observations[i]["error"]}
            if reset:
                context["after_reset"] = True
            yield clean, context
    print(dict(stats))


def prepare(source, root, seeds, count, repairs, dynamic=0):
    info = json.loads(source.with_suffix(".json").read_text())
    parent = Path(info["adapter"])
    if info["traces"] != digest(source) or info["sha256"] != digest(parent / "adapter_model.safetensors"):
        raise ValueError("Scout identity mismatch")
    selected = list(mine(lines(source), after_reset=dynamic > 0))
    if not 0 <= dynamic <= repairs:
        raise ValueError("Invalid dynamic repair quota")
    if not 0 < repairs <= min(len(selected), count) or count % 4:
        raise ValueError("Insufficient independent recovery examples or incomplete batches")
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = {"accepted": {"adapter": str(parent), "reward": asdict(Reward())}}
    state = root / "parent.json"
    if state.exists() and json.loads(state.read_text())["accepted"]["adapter"] != str(parent):
        raise ValueError("Changed parent. Use another release directory")
    for seed in seeds:
        directory = root / str(seed)
        directory.mkdir(exist_ok=True)
        rng = random.Random(seed)
        if dynamic:
            chosen = rng.sample([x for x in selected if x[0].task.version == 3], repairs - dynamic)
            chosen.extend(rng.sample([x for x in selected if x[0].task.version == 4], dynamic))
        else:
            chosen = rng.sample(selected, repairs)
        experts = [t for t, _ in chosen]
        for i in range(count - repairs):
            task = scenario_task({"plan_first": True}, "train", i % 4 + 1, seed, i // 4)
            experts.append(Trace.load(synthesize(task, guided=False)["reference"]))
        if len({t.task for t in experts}) != count:
            raise ValueError("Duplicate task")
        for t in experts:
            validate_expert(t, "basic")
        manifest = {
            "protocol": PROTOCOL,
            "prompt": "basic",
            "seed": seed,
            "scout": info,
            "count": count,
            "recoveries": repairs,
            "errors": dict(Counter(row["error"] for _, row in chosen)),
            "stages": dict(Counter(t.task.version for t in experts)),
        }
        if (directory / "manifest.json").exists():
            old = json.loads((directory / "manifest.json").read_text())
            if any(old[k] != json.loads(json.dumps(v)) for k, v in manifest.items()):
                raise ValueError("Use another release directory")
            if any(digest(directory / name) != sha for name, sha in old["files"].items()):
                raise ValueError("Published release changed")
            continue
        write(directory / "experts.jsonl", map(asdict, experts))
        write(directory / "recovery_contexts.jsonl", (item for _, item in chosen))
        manifest["files"] = {p.name: digest(p) for p in directory.glob("*.jsonl")}
        save(directory / "manifest.json", manifest)
        print(seed, manifest["stages"], manifest["errors"])
    save(state, checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scout", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--repairs", type=int, default=40)
    parser.add_argument("--dynamic", type=int, default=0, help="Reserve V4 corrections after matched resets")
    args = parser.parse_args()
    prepare(args.scout, args.output, args.seeds, args.count, args.repairs, args.dynamic)
