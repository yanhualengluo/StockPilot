"""Paired single-trajectory evaluation on a fresh balanced StockPilot panel."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from stockpilot.rl.continual import save
from stockpilot.rl.environment import encode, scenario_task
from stockpilot.rl.evaluation import evaluate
from stockpilot.rl.move_rollout import run_ensemble
from stockpilot.rl.moves import AllocationPolicy, MovePolicy, ValuePolicy
from stockpilot.rl.rewards import verify
from stockpilot.synthesis.export import digest
from training.learn_moves import engine


def paired(differences, seed, repetitions=20000):
    """Crossed bootstrap of training seeds and paired tasks within each skill."""
    delta = np.asarray(differences, dtype=float)
    if delta.ndim != 3 or min(delta.shape) < 1 or not np.isfinite(delta).all():
        raise ValueError("Expected complete [training seed, skill, paired task] data")
    n, stages, tasks = delta.shape
    rng = np.random.default_rng(seed)
    sampled = []
    for start in range(0, repetitions, 128):
        size = min(128, repetitions - start)
        rows = rng.integers(n, size=(size, n, 1, 1))
        indices = rng.integers(tasks, size=(size, 1, stages, tasks))
        sampled.extend(delta[rows, np.arange(stages)[None, None, :, None], indices].mean((1, 2, 3)))
    return {
        "gain_pp": float(100 * delta.mean()),
        "per_seed_pp": (100 * delta.mean((1, 2))).tolist(),
        "ci95_pp": (100 * np.quantile(sampled, [0.025, 0.975])).tolist(),
    }


def load_heads(folder, setup, adapter):
    bank = setup["bank"]
    for key, filename in (("adapter", "adapter_model.safetensors"), ("config", "adapter_config.json")):
        if digest(adapter / filename) != bank[key]:
            raise ValueError("Incompatible SFT adapter")
    receipt = json.loads((folder / "complete.json").read_text())
    heads = {"baseline": None}
    method = setup.get("method", "warm")
    if method == "terminal":
        arms = dict.fromkeys(("keep", "bc", "rl"), AllocationPolicy)
    elif method == "value":
        arms = dict.fromkeys(("keep", "bc", "uniform", "local", "rl"), ValuePolicy)
        arms["continued"] = MovePolicy
    elif method == "warm":
        arms = dict.fromkeys(("sft", "continued", "local", "local_bc", "rl"), MovePolicy)
    else:
        raise ValueError("Unknown training method")
    for seed in setup["seeds"]:
        for arm, make_policy in arms.items():
            key = f"{seed}/{arm}"
            path = folder / (key + ".pt")
            if digest(path) != receipt[key + ".pt"]:
                raise ValueError(f"Inconsistent weights for {key}")
            model = make_policy()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            heads[key] = model.eval()
    return heads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=("dev", "eval"), default="dev")
    parser.add_argument("--per-skill", type=int, default=48)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.per_skill < 1:
        parser.error("Use a positive task count")
    torch.set_num_threads(1)
    root = args.output
    setup = json.loads((args.run / "setup.json").read_text())
    heads = load_heads(args.run, setup, args.adapter)
    root.mkdir(parents=True, exist_ok=False)
    tasks = [
        scenario_task({}, args.split, v, args.seed, i) for v in range(1, 5) for i in range(args.per_skill)
    ]
    save(
        root / "protocol.json",
        {
            "setup": digest(args.run / "setup.json"),
            "weights": digest(args.run / "complete.json"),
            "seed": args.seed,
            "tasks": [asdict(t) for t in tasks],
            "max_tokens": 96,
            "temperature": 0,
            "n": 1,
        },
    )
    llm, adapter, params = engine(setup["bank"]["model"], args.adapter.resolve(), args.seed)
    rows = {name: [] for name in heads}
    with (root / "traces.jsonl").open("x") as log:
        for start in range(0, len(tasks), 16):
            batch = tasks[start : start + 16]
            for name, episodes in run_ensemble(llm, adapter, batch, params, heads).items():
                if [e.trace.task for e in episodes] != batch:
                    raise ValueError("Missing or reordered tasks")
                rows[name].extend(episodes)
                for ep in episodes:
                    log.write(encode({"arm": name, **asdict(ep)}) + "\n")
            log.flush()
    metrics, success = {}, {}
    for name, episodes in rows.items():
        traces = [ep.trace for ep in episodes]
        metrics[name] = dict(
            evaluate(traces, 4),
            tokens=sum(ep.tokens for ep in episodes),
            executed_tokens=sum(ep.executed_tokens for ep in episodes),
            edits=sum(ep.edits for ep in episodes),
        )
        success[name] = np.array([int(verify(t.replay()).success) for t in traces])
    comparisons = {}
    if setup.get("method") in {"terminal", "value"}:
        for seed in setup["seeds"]:
            for original, initial in zip(rows["baseline"], rows[f"{seed}/keep"], strict=True):
                if (
                    initial.edits
                    or original.trace != initial.trace
                    or original.tokens != initial.tokens
                    or original.executed_tokens != initial.executed_tokens
                ):
                    raise ValueError("Initial editor is not the exact unmodified policy")
    for other in ("baseline", *sorted({name.split("/")[1] for name in heads if "/" in name} - {"rl"})):
        delta = [
            success[f"{seed}/rl"] - success[other if other == "baseline" else f"{seed}/{other}"]
            for seed in setup["seeds"]
        ]
        comparisons[other] = paired(np.array(delta).reshape(len(delta), 4, -1), args.seed)
    save(root / "summary.json", {"results": metrics, "rl_vs": comparisons})
    print("Mean solved", fmean(metrics[f"{s}/rl"]["solved"] for s in setup["seeds"]), comparisons)


if __name__ == "__main__":
    main()
