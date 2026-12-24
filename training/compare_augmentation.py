"""Compare paired planner releases before and after the same frozen terminal policy, on fresh dev tasks."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from stockpilot.rl.continual import artifacts, save
from stockpilot.rl.credit import seed_for
from stockpilot.rl.environment import Environment, Trace, parse, scenario_task
from stockpilot.rl.move_rollout import run_ensemble
from stockpilot.rl.rewards import verify
from stockpilot.synthesis.export import digest, lines
from training.compare_moves import load_heads, paired
from training.learn_moves import engine


def read(path):
    return json.loads(path.read_text())


def check_pair(parent, release, native, candidate):
    comparison = read(release / "comparison.json")
    seed = comparison["seed"]
    jobs = []
    stamps = {}
    for arm, run in (("native", native), ("targeted", candidate)):
        job_dir = run / "supervised"
        directory = release / arm
        manifest = read(directory / "manifest.json")
        completed = read(job_dir / "completed.json")
        job = read(job_dir / "job.json")
        cfg = job["config"]
        metrics = read(job_dir / "metrics.json")
        contexts = {
            Trace.load(r["failure"]).task.key: r for r in lines(directory / "recovery_contexts.jsonl")
        }
        if not (
            completed["artifacts"] == artifacts(job_dir)
            and cfg["sft_manifest"]
            == comparison["arms"][arm]["manifest"]
            == digest(directory / "manifest.json")
            and all(digest(directory / k) == value for k, value in manifest["files"].items())
            and manifest["paired_order"]
            and manifest["scout"]["sha256"] == digest(parent / "adapter_model.safetensors")
            and Path(job["adapter"]) == parent.resolve()
            and job["mode"] == "sft"
            and job["seed"] == seed_for(seed_for(seed_for(seed, "supervised-skills"), 0), "supervised")
            and job["rows"] == list(lines(directory / "experts.jsonl"))
            and all(r["task"]["split"] == "train" for r in job["rows"])
            and cfg["recovery_contexts"] == contexts
            and bool(contexts) == (arm == "targeted")
            and all(metrics[k] == manifest[k] for k in ("input_tokens", "action_tokens", "recoveries"))
            and cfg["action_tokens"] == 96
            and cfg["sft_tasks"] == manifest["count"]
        ):
            raise ValueError(f"Unverified {arm} training inputs or weights")
        jobs.append(
            (
                {
                    k: v
                    for k, v in cfg.items()
                    if k not in ("sft_manifest", "recovery_contexts", "sft_release")
                },
                metrics["action_tokens"],
                metrics["updates"],
            )
        )
        stamps[arm] = {
            "artifacts": completed["artifacts"],
            "train_seconds": completed["seconds"],
            **{k: metrics[k] for k in ("input_tokens", "action_tokens", "updates", "recoveries")},
        }
    if jobs[0] != jobs[1]:
        raise ValueError("Mismatched paired training configurations")
    return seed, stamps


def prepare(args):
    setup = read(args.terminal / "setup.json")
    if setup["method"] != "terminal":
        raise ValueError("Expected a terminal GRPO checkpoint")
    policy = load_heads(args.terminal, setup, args.parent)[f"{args.head_seed}/rl"]
    adapters = {"parent": args.parent}
    runs = {}
    for release, native, targeted in args.pair:
        seed, stamp = check_pair(args.parent, release, native, targeted)
        if str(seed) in runs:
            raise ValueError("Repeated training seed")
        runs[str(seed)] = stamp
        for kind, folder in (("native", native), ("targeted", targeted)):
            adapters[f"{kind}-{seed}"] = folder / "supervised/lora_adapter"
    tasks = [
        scenario_task({}, "dev", v, args.panel_seed, i) for v in range(1, 5) for i in range(args.per_skill)
    ]
    spec = {
        "runs": runs,
        "tasks": [asdict(t) for t in tasks],
        "panel_seed": args.panel_seed,
        "engine_seed": args.engine_seed,
        "shards": args.shards,
        "batch": args.batch,
        "head": digest(args.terminal / str(args.head_seed) / "rl.pt"),
        "parent": setup["bank"],
        "source": digest(Path(__file__)),
        "max_tokens": 96,
        "temperature": 0,
        "n": 1,
    }
    return tasks, adapters, policy, spec


def indices(tasks, shard, count):
    return [i for i, t in enumerate(tasks) if (t.index + t.index // count) % count == shard]


def evaluate(args, tasks, adapters, policy, spec):
    from vllm.lora.request import LoRARequest

    if torch.cuda.device_count() != 1:
        raise ValueError("Each worker requires a single visible GPU")
    out = args.output / str(args.shard)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "protocol.json"
    if path.exists() and read(path) != spec:
        raise ValueError("Protocol changed. Choose a new output directory")
    save(path, spec)
    model = Path(spec["parent"]["model"])
    llm, _, params = engine(model, args.parent, args.engine_seed)
    ids = indices(tasks, args.shard, args.shards)
    for n, (name, adapter) in enumerate(adapters.items(), 1):
        lora = LoRARequest(name, n, str(adapter.resolve()))
        result = []
        for offset in range(0, len(ids), args.batch):
            batch = ids[offset : offset + args.batch]
            group = [tasks[i] for i in batch]
            rollouts = run_ensemble(llm, lora, group, params, {"sft": None, "rl": policy})
            for arm, episodes in rollouts.items():
                for i, ep in zip(batch, episodes, strict=True):
                    if ep.trace.task != tasks[i]:
                        raise ValueError("Task order changed")
                    ep.trace.replay()
                    result.append(
                        {
                            "i": i,
                            "arm": arm,
                            "trace": asdict(ep.trace),
                            "tokens": ep.tokens,
                            "executed": ep.executed_tokens,
                            "edits": ep.edits,
                            "proposals": ep.proposals,
                        }
                    )
        save(
            out / f"{name}.json",
            {"protocol": digest(path), "device": torch.cuda.get_device_name(), "records": result},
        )
        print(args.shard, name, len(ids), flush=True)
    save(out / "receipt.json", {name: digest(out / f"{name}.json") for name in adapters})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--terminal", type=Path, required=True)
    parser.add_argument("--head-seed", type=int, required=True)
    parser.add_argument(
        "--pair",
        type=Path,
        nargs=3,
        action="append",
        required=True,
        metavar=("RELEASE", "NATIVE", "TARGETED"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel-seed", type=int, required=True)
    parser.add_argument("--engine-seed", type=int, required=True)
    parser.add_argument("--per-skill", type=int, default=64)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if not (0 <= args.shard < args.shards <= args.per_skill and 0 < args.batch <= 64):
        parser.error("Invalid shard or batch size")
    torch.set_num_threads(1)
    prepared = prepare(args)
    if not args.score:
        evaluate(args, *prepared)
    if args.score or args.shards == 1:
        score(args, *prepared)


def score(args, tasks, adapters, policy, spec):
    results = {}
    receipts = []
    for shard in range(args.shards):
        directory = args.output / str(shard)
        protocol = directory / "protocol.json"
        if read(protocol) != spec:
            raise ValueError("Mismatched shards")
        receipts.append(digest(directory / "receipt.json"))
        expected = indices(tasks, shard, args.shards)
        for name in adapters:
            path = directory / f"{name}.json"
            data = read(path)
            if (
                read(directory / "receipt.json")[name] != digest(path)
                or data["protocol"] != digest(protocol)
                or sorted((r["arm"], r["i"]) for r in data["records"])
                != [(arm, i) for arm in ("rl", "sft") for i in expected]
            ):
                raise ValueError("Incomplete or changed records")
            for row in data["records"]:
                i = row["i"]
                trace = Trace.load(row["trace"])
                if trace.task != tasks[i]:
                    raise ValueError("Trace task drift")
                verdict = verify(trace.replay())
                env = Environment(trace.task)
                action = next(
                    (parse(s) for s in trace.actions if parse(s).get("tool") in ("plan", "finish")), {}
                )
                results[name, row["arm"], i] = {
                    "success": int(verdict.success),
                    "clean": int(verdict.success and not verdict.rejections),
                    "wrong_quantity": int(action.get("shortage") != env.destination.shortage),
                    "calls": verdict.calls,
                    "rejections": verdict.rejections,
                    "generated": row["tokens"],
                    "executed": row["executed"],
                }
    n = len(tasks)
    arms = {}
    vector = {}
    for method in ("rl", "sft"):
        for name in adapters:
            obs = [results[name, method, i] for i in range(n)]
            stats = {k: sum(r[k] for r in obs) for k in obs[0]}
            z = np.asarray([r["success"] for r in obs]).reshape(4, -1)
            vector[name, method] = z
            arms[f"{name}/{method}"] = {**stats, "by_stage": z.sum(1).tolist()}
    contrasts = {}
    for method in ("rl", "sft"):
        for old, new in (("native", "targeted"), ("parent", "targeted"), ("parent", "native")):
            before = np.stack(
                [vector["parent" if old == "parent" else f"{old}-{s}", method] for s in spec["runs"]]
            )
            after = np.stack([vector[f"{new}-{s}", method] for s in spec["runs"]])
            delta = after - before
            result = paired(delta, args.panel_seed)
            result["wins"] = np.sum(delta > 0, axis=(1, 2)).tolist()
            result["losses"] = np.sum(delta < 0, axis=(1, 2)).tolist()
            result["history_loss"] = (
                np.sum(delta[:, :3] < 0, axis=(1, 2)) / np.maximum(1, before[:, :3].sum((1, 2)))
            ).tolist()
            contrasts[f"{new}_minus_{old}/{method}"] = result
    summary = {
        "n": n,
        "seeds": list(spec["runs"]),
        "protocol": digest(args.output / "0/protocol.json"),
        "receipts": receipts,
        "arms": arms,
        "contrasts": contrasts,
    }
    save(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
