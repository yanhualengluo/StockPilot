"""P1 and P2: matched static, rehearsal-only and rehearsal-with-admission policies."""

import argparse
import copy
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from stockpilot.rl.__main__ import load_config
from stockpilot.rl.continual import check_adapter, save
from stockpilot.rl.credit import seed_for
from stockpilot.rl.environment import encode, scenario_task
from stockpilot.rl.evaluation import admission, evaluate
from stockpilot.rl.move_rollout import run_ensemble
from stockpilot.rl.move_train import terminal_step
from stockpilot.rl.moves import AllocationPolicy
from stockpilot.rl.rewards import verify
from stockpilot.rl.routing import K
from stockpilot.synthesis.export import digest
from training.compare_moves import paired
from training.learn_moves import engine
from training.train_terminal import runtime_stats, serialize

ARMS = ("static", "rehearsal", "governed")
BATCH = 6


def schedule(seed, batches):
    """Each later rehearsal batch replaces one slot with an earlier training request."""
    rng = random.Random(seed)
    previous = []
    for stage in range(2, 5):
        current = [scenario_task({}, "train", stage, seed, i) for i in range(batches * BATCH)]
        rng.shuffle(current)
        review = current.copy()
        if previous:
            review[BATCH - 1 :: BATCH] = rng.sample(previous, batches)
        previous.extend(t for t in review if t.version == stage)
        yield stage, {"static": current, "rehearsal": review, "governed": review}


def panel(split, seed, stage, count):
    return [scenario_task({}, split, v, seed, i) for v in range(1, stage + 1) for i in range(count)]


def fit_stage(runtime, learners, tasks, ref, seed, stream):
    """Share identical deterministic model prefixes, never replay off-policy actions."""
    llm, adapter, params = runtime
    candidates = copy.deepcopy(learners)
    report = defaultdict(list)
    for start in range(0, len(tasks["static"]), BATCH):
        groups = defaultdict(list)
        for name in ARMS:
            groups[tuple(tasks[name][start : start + BATCH])].append(name)
        for batch, names in groups.items():
            policies = {n: candidates[n][0] for n in names}
            generators = {n: torch.Generator().manual_seed(seed_for(seed, start)) for n in names}
            rows = run_ensemble(llm, adapter, batch, params, policies, generators=generators)
            for name, episodes in rows.items():
                if [e.trace.task for e in episodes] != [t for t in batch for _ in range(K)]:
                    raise ValueError("Mismatched training budget")
                for ep in episodes:
                    stream.write(encode({"arm": name, **serialize(ep)}) + "\n")
                policy, opt = candidates[name]
                stats = terminal_step(policy, ref, opt, episodes, outcome_only=True)
                stats["tokens"] = sum(e.tokens for e in episodes)
                stats["calls"] = sum(len(e.trace.actions) for e in episodes)
                stats["updated"] = bool(stats["decisions"])
                report[name].append(stats)
        stream.flush()
    return candidates, report


def score(runtime, heads, tasks, stage, stream):
    llm, adapter, params = runtime
    traces = {k: [] for k in heads}
    for start in range(0, len(tasks), 16):
        batch = tasks[start : start + 16]
        for name, episodes in run_ensemble(llm, adapter, batch, params, heads).items():
            if [e.trace.task for e in episodes] != batch:
                raise ValueError("Mismatched panel")
            for ep in episodes:
                stream.write(encode({"stage": stage, "arm": name, **serialize(ep)}) + "\n")
                traces[name].append(ep.trace)
    return {n: evaluate(ts, stage) for n, ts in traces.items()}, {
        n: np.array([int(verify(t.replay()).success) for t in ts]) for n, ts in traces.items()
    }


def choose(learners, candidates, scores, stage, gate):
    decisions = {}
    for name in ARMS:
        result = admission(scores[name + "_before"], scores[name], stage, gate)
        # V2 is the shared initialization for every arm. Only V3+ have history to rehearse.
        use = stage == 2 or name != "governed" or result["accepted"]
        decisions[name] = dict(result, applied=use)
        if use:
            # Commit or roll back both parameters and Adam moments.
            learners[name] = candidates[name]
    return decisions


def run(args):
    torch.set_num_threads(1)
    if args.panel_seed == args.seed:
        raise ValueError("Separate the gate and reporting panels")
    if torch.cuda.device_count() != 1 or min(args.batches, args.dev, args.per_skill) < 1:
        raise ValueError("Expected a single GPU and positive budgets")
    check_adapter(args.adapter)
    gate = load_config(Path("training/agent.toml"))["gate"]
    stages = list(schedule(args.seed, args.batches))
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    setup = {
        "seed": args.seed,
        "model": str(args.model.resolve()),
        "adapter": digest(args.adapter / "adapter_model.safetensors"),
        "config": digest(args.adapter / "adapter_config.json"),
        "source": digest(Path(__file__)),
        "panel_seed": args.panel_seed,
        "group_size": K,
        "batch": BATCH,
        "terminal_lr": 0.5,
        "kl": 0.01,
        "gate": gate,
        "dev": args.dev,
        "per_skill": args.per_skill,
        "objective": "verify.success",
        "schedule": {v: {n: [asdict(t) for t in ts] for n, ts in plans.items()} for v, plans in stages},
    }
    save(root / "setup.json", setup)
    runtime = engine(args.model.resolve(), args.adapter.resolve(), args.seed)
    ref = AllocationPolicy().requires_grad_(False)
    learners = {}
    for name in ARMS:
        model = AllocationPolicy()
        learners[name] = model, torch.optim.AdamW(model.parameters(), lr=setup["terminal_lr"], weight_decay=0)
    report, archived = {}, {"initial": ref}
    with (root / "train.jsonl").open("x") as train, (root / "dev.jsonl").open("x") as dev:
        for stage, tasks in stages:
            candidates, training = fit_stage(runtime, learners, tasks, ref, seed_for(args.seed, stage), train)
            heads = {name + "_before": learners[name][0] for name in ARMS}
            heads.update({name: candidates[name][0] for name in ARMS})
            scores, _ = score(runtime, heads, panel("dev", args.seed, stage, args.dev), stage, dev)
            decisions = choose(learners, candidates, scores, stage, gate)
            for name, (model, optimizer) in learners.items():
                torch.save(
                    {"model": model.state_dict(), "optimizer": optimizer.state_dict()},
                    root / f"v{stage}-{name}.pt",
                )
                archived[f"{stage}/{name}"] = copy.deepcopy(model).requires_grad_(False)
            report[stage] = {"training": training, "dev": scores, "decisions": decisions}
            save(root / "stages.json", report)
            print("V", stage, "updated", decisions["governed"]["applied"], flush=True)

    # A second dev panel is never used for admission. Do not open the confirmation split.
    tasks = panel("dev", args.panel_seed, 4, args.per_skill)
    with (root / "reporting.jsonl").open("x") as log:
        _, outcomes = score(runtime, archived, tasks, 4, log)
    prior = {name: outcomes["initial"] for name in ARMS}
    for v, _ in stages:
        report[v]["reporting_dev"] = {}
        for name in ARMS:
            stop, start = args.per_skill * v, args.per_skill * (v - 1)
            success = outcomes[f"{v}/{name}"]
            old = prior[name][:start]
            report[v]["reporting_dev"][name] = {
                "success": float(success[:stop].mean()),
                "new_success": float(success[start:stop].mean()),
                "forgetting": float(((old == 1) & (success[:start] == 0)).sum() / max(1, old.sum())),
                "rescued": int((success[:stop] > prior[name][:stop]).sum()),
                "regressed": int((success[:stop] < prior[name][:stop]).sum()),
            }
            prior[name] = success
    contrasts = {}
    for arm, other in (("governed", "static"), ("rehearsal", "static"), ("governed", "rehearsal")):
        delta = outcomes[f"4/{arm}"] - outcomes[f"4/{other}"]
        contrasts[arm + "_vs_" + other] = paired(delta.reshape(1, 4, -1), args.panel_seed)
    stats = runtime_stats()
    if stats["ray_initialized"] or stats["world_size"] != 1:
        raise RuntimeError("Unexpected distributed runtime")
    save(root / "summary.json", {"stages": report, "comparisons": contrasts, "runtime": stats})
    print(contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=Path(".runtime/initial-rl-attribution/lora_adapter"))
    parser.add_argument("--model", type=Path, default=Path(".runtime/Qwen3-4B"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=71471)
    parser.add_argument("--panel-seed", type=int, default=73219)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--dev", type=int, default=12)
    parser.add_argument("--per-skill", type=int, default=48)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
