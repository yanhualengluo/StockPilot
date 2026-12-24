"""Paired evaluation of frozen policies with identical actions, observations and budgets."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from stockpilot.decision_agent import run_policy
from stockpilot.rl.continual import check_adapter, read_traces, save
from stockpilot.rl.credit import seed_for
from stockpilot.rl.environment import Environment, encode, scenario_task
from stockpilot.rl.evaluation import evaluate
from stockpilot.rl.rewards import verify
from stockpilot.synthesis.export import digest


def compare(left, right):
    if not left or [t.task for t in left] != [t.task for t in right]:
        raise ValueError("Expected identical nonempty ordered tasks")
    if any(t.task.split != "eval" for t in left):
        raise ValueError("Only unseen evaluation scenarios can be compared")
    wins = losses = 0
    for original, candidate in zip(left, right, strict=True):
        a, b = (verify(t.replay()).success for t in (original, candidate))
        wins += int(b and not a)
        losses += int(a and not b)
    return {
        "tasks": len(left),
        "improved": wins,
        "regressed": losses,
        "gain_pp": 100 * (wins - losses) / len(left),
    }


def main():
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=".runtime/Qwen3-4B")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", action="append", required=True, help="name=LoRA directory")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--plan-candidates", type=int, default=1, help="Total samples per eligible plan")
    parser.add_argument("--memory", type=float, default=0.56)
    parser.add_argument("--seed", type=int, default=seed_for(1729, "same-stockpilot-agent", 0))
    args = parser.parse_args()
    if args.plan_candidates < 1 or args.n < 1:
        parser.error("Both sample counts must be positive")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    paths = {}
    for spec in args.adapter:
        name, path = spec.split("=", 1)
        if not name.isidentifier() or name in paths or name == "base":
            parser.error("Each adapter requires a unique identifier")
        paths[name] = Path(path).resolve()
        check_adapter(paths[name])
    tasks = [
        scenario_task({"plan_first": True, "prompt": "basic"}, "eval", v, args.seed, i)
        for v in range(1, 5)
        for i in range(args.n)
    ]
    stamp = {
        "model": str(Path(args.model).resolve()),
        "seed": args.seed,
        "temperature": 0,
        "action_tokens": 96,
        "memory": args.memory,
        "n": args.n,
        "prompts": [Environment(tasks[i]).messages()[0] for i in range(0, len(tasks), args.n)],
    }
    if args.plan_candidates > 1:
        stamp.update(plan_candidates=args.plan_candidates, proposal_temperature=1.0)
    for name, value in [("tasks", [asdict(t) for t in tasks]), ("protocol", stamp)]:
        target = root / f"{name}.json"
        if target.exists() and json.loads(target.read_text()) != value:
            raise ValueError("Changed scenario or decoding protocol")
        save(target, value)
    engine = LLM(
        model=args.model,
        enable_lora=True,
        max_lora_rank=16,
        max_loras=1,
        enable_prefix_caching=False,
        max_num_seqs=16,
        max_num_batched_tokens=4096,
        max_model_len=4864,
        dtype="bfloat16",
        enforce_eager=True,
        seed=args.seed,
        generation_config="vllm",
        gpu_memory_utilization=args.memory,
    )
    params = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, max_tokens=96, seed=args.seed)
    all_traces = {}
    results = {}
    for i, (name, path) in enumerate({"base": None, **paths}.items()):
        data = root / f"policy-{name}.jsonl"
        meta = root / f"policy-{name}.json"
        sha = digest(path / "adapter_model.safetensors") if path else None
        if not meta.exists():
            lora = LoRARequest(name, i, str(path)) if path else None
            tokens = 0
            with data.with_suffix(".part").open("w") as stream:
                for start in range(0, len(tasks), args.n):
                    rows, used = run_policy(
                        engine,
                        lora,
                        tasks[start : start + args.n],
                        params,
                        plan_candidates=args.plan_candidates,
                        seed=args.seed,
                    )
                    tokens += used
                    for trace in rows:
                        stream.write(encode(asdict(trace)) + "\n")
                    stream.flush()
                    print(
                        name,
                        rows[0].task.version,
                        evaluate(rows, rows[0].task.version)["solved"],
                        "/",
                        args.n,
                        flush=True,
                    )
            data.with_suffix(".part").replace(data)
            save(
                meta,
                {
                    "adapter": sha,
                    "tokens": tokens,
                    "traces": digest(data),
                    "protocol": digest(root / "protocol.json"),
                },
            )
        info = json.loads(meta.read_text())
        if (
            info["adapter"] != sha
            or info["traces"] != digest(data)
            or info["protocol"] != digest(root / "protocol.json")
        ):
            raise ValueError("Adapter, protocol or traces changed")
        rows = read_traces(data)
        if [t.task for t in rows] != tasks:
            raise ValueError("Evaluation task mismatch")
        results[name] = {
            "solved": sum(verify(t.replay()).success for t in rows),
            "calls_per_task": fmean(len(t.actions) for t in rows),
            "generated_tokens": info["tokens"],
            "skills": {v: evaluate([t for t in rows if t.task.version == v], v) for v in range(1, 5)},
            "vs": {other: compare(ref, rows) for other, ref in all_traces.items()},
        }
        all_traces[name] = rows
        save(root / "policy-results.json", results)


if __name__ == "__main__":
    main()
