"""Collect authentic train failures or evaluate frozen adapters using the deployed planner."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from stockpilot.decision_agent import run_policy
from stockpilot.rl.continual import check_adapter, save
from stockpilot.rl.environment import Trace, scenario_task
from stockpilot.rl.rewards import verify
from stockpilot.synthesis.export import digest, lines, write


def main():
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(".runtime/Qwen3-4B"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", action="append", required=True, help="name=LoRA directory")
    parser.add_argument("--split", choices=["train", "dev", "eval"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--counts", type=int, nargs=4, required=True)
    parser.add_argument("--memory", type=float, default=0.56)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    tasks = [
        scenario_task({"plan_first": True, "prompt": "basic"}, args.split, stage, args.seed, i)
        for stage, count in enumerate(args.counts, 1)
        for i in range(count)
    ]
    config = {
        "model": str(args.model.resolve()),
        "tasks": [asdict(t) for t in tasks],
        "batch": args.batch,
        "memory": args.memory,
        "action_tokens": 96,
        "temperature": 0,
        "plan_candidates": 1,
    }
    protocol = root / "protocol.json"
    if not tasks or (protocol.exists() and json.loads(protocol.read_text()) != config):
        raise ValueError("Empty or changed evaluation protocol")
    save(protocol, config)
    engine = LLM(
        model=config["model"],
        enable_lora=True,
        max_lora_rank=16,
        max_loras=1,
        enable_prefix_caching=True,
        max_num_seqs=args.batch,
        max_num_batched_tokens=8192,
        max_model_len=4864,
        dtype="bfloat16",
        enforce_eager=True,
        seed=args.seed,
        generation_config="vllm",
        gpu_memory_utilization=args.memory,
    )
    params = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, max_tokens=96, seed=args.seed)
    for i, entry in enumerate(args.adapter, 1):
        name, raw = entry.split("=", 1)
        if not name.isidentifier() or name == "protocol":
            raise ValueError(name)
        path = Path(raw).resolve()
        check_adapter(path)
        lora = LoRARequest(name, i, str(path))
        data, meta = root / f"{name}.jsonl", root / f"{name}.json"
        identity = {
            "adapter": str(path),
            "sha256": digest(path / "adapter_model.safetensors"),
            "protocol": digest(protocol),
        }
        if meta.exists():
            stamp = json.loads(meta.read_text())
            if stamp["traces"] != digest(data) or any(stamp[k] != v for k, v in identity.items()):
                raise ValueError("Changed policy or traces")
            continue
        all_rows, tokens = [], 0
        for start in range(0, len(tasks), args.batch):
            rows, used = run_policy(engine, lora, tasks[start : start + args.batch], params, seed=args.seed)
            tokens += used
            all_rows.extend(rows)
            print(name, start, sum(verify(t.replay()).success for t in rows), len(rows), flush=True)
        write(data, (asdict(t) for t in all_rows))
        if [Trace.load(r).task for r in lines(data)] != tasks:
            raise ValueError("Incomplete task coverage")
        save(meta, dict(identity, traces=digest(data), generated_tokens=tokens))


if __name__ == "__main__":
    main()
