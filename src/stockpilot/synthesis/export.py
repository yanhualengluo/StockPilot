"""Public model inputs and private replay evidence are serialized separately."""

import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from ..rl.environment import PLANNER_PROTOCOL, Task, Trace, encode, parse
from ..rl.rewards import verify
from .agents import history, repair_mode, validate_pair
from .evolution import from_trace
from .graph import combinations, signature, synthesize
from .quality import Index, check, with_plan_defaults


def lines(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def _restore_schema(batch):
    # Arrow unions the keys of all nested structs. StockPilot never emits JSON null
    # for optional parameters, so remove only the padding introduced by Arrow.
    def restore(value):
        if isinstance(value, dict):
            return {k: restore(v) for k, v in value.items() if v is not None}
        if isinstance(value, list):
            return [restore(v) for v in value]
        return value

    return restore(batch)


def load_hf_sft(path, **kwargs):
    """Read tool calls with their original per-function argument schema in HF Datasets."""
    from datasets import load_dataset

    return load_dataset("json", data_files=str(path), split="train", **kwargs).with_transform(_restore_schema)


def write(path, records):
    tmp = path.with_suffix(".part")
    with tmp.open("w") as stream:
        for item in records:
            stream.write(encode(item) + "\n")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def task_data(row):
    return {
        k: row[k]
        for k in (
            "id",
            "task",
            "family",
            "features",
            "initial",
            "events",
            "tools",
            "prompt",
            "verifier",
            "goal",
            "sku",
        )
    }


def verl_row(row, index):
    return {
        "data_source": "stockpilot",
        "ability": "stock_v" + str(row["task"]["version"]),
        "prompt": row["prompt"],
        "reward_model": {"style": "rule", "ground_truth": row["id"]},
        "extra_info": {"index": index, "split": row["task"]["split"], "scenario": encode(task_data(row))},
    }


def to_sft(row, trace):
    if trace.task.spec:
        return function_sft(row, trace)
    # Native policies emit the raw JSON object, never a nested function_call.
    messages = history(trace, len(trace.actions) - 1)
    messages.append({"role": "assistant", "content": trace.actions[-1]})
    tags = {"assistant": "gpt", "user": "human"}
    turns = [{"from": tags[m["role"]], "value": m["content"]} for m in messages[1:]]
    return (
        {"id": row["id"], "messages": messages},
        {"system": messages[0]["content"], "conversations": turns},
    )


def function_sft(row, trace):
    messages = [dict(item) for item in row["prompt"]]
    base = messages[0]["content"]
    messages[0]["content"] = "每轮调用一个工具。" + (
        base.split("\n", 1)[1] if trace.task.spec else base.split("。", 2)[-1]
    )
    turns = [{"from": "human", "value": messages[1]["content"]}]
    for i, (raw, obs) in enumerate(zip(trace.actions, trace.observations, strict=True)):
        act = parse(raw)
        name = act.pop("tool")
        fn, call_id = {"name": name, "arguments": act}, f"call_{i}"
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": call_id, "type": "function", "function": fn}],
            }
        )
        messages.append({"role": "tool", "name": name, "content": encode(obs), "tool_call_id": call_id})
        if "user" in obs:
            messages.append({"role": "user", "content": obs["user"]})
        turns.append({"from": "function_call", "value": encode(fn)})
        if i < len(trace.actions) - 1:
            turns.append({"from": "observation", "value": encode(obs)})
    # ShareGPT requires an assistant/function at the end. The terminal ACK is kept in the HF trace.
    return (
        {"messages": messages, "tools": row["tools"], "id": row["id"]},
        {
            "conversations": turns,
            "system": messages[0]["content"],
            "tools": encode([r["function"] for r in row["tools"]]),
        },
    )


def to_dpo(pair):
    good, bad = Trace.load(pair["recovered"]), Trace.load(pair["failure"])
    i = pair["index"]
    if (
        good.task != bad.task
        or pair["prompt"] != history(good, i)
        or history(bad, i) != pair["prompt"]
        or pair["chosen"] != good.actions[i]
        or pair["rejected"] != bad.actions[i]
    ):
        raise ValueError("Preference context drift")
    hf = {"prompt": pair["prompt"], "id": good.task.key}
    tags = {"assistant": "gpt", "user": "human"}
    llama = {
        "system": pair["prompt"][0]["content"],
        "conversations": [{"from": tags[m["role"]], "value": m["content"]} for m in pair["prompt"][1:]],
    }
    for side in ("chosen", "rejected"):
        hf[side] = [{"role": "assistant", "content": pair[side]}]
        llama[side] = {"from": "gpt", "value": pair[side]}
    return hf, llama


LLAMA = {
    "stock_sft": {
        "file_name": "llama_sft.jsonl",
        "formatting": "sharegpt",
        "columns": {"messages": "conversations", "system": "system", "tools": "tools"},
    },
    "stock_dpo": {
        "file_name": "llama_dpo.jsonl",
        "formatting": "sharegpt",
        "ranking": True,
        "columns": {
            "messages": "conversations",
            "system": "system",
            "chosen": "chosen",
            "rejected": "rejected",
        },
    },
}


def rank(job):
    return sorted(
        (c for c in job["candidates"] if not c["review"]["reasons"]),
        key=lambda c: (-c["review"]["score"], len(c["trace"]["actions"]), c["origin"]),
    )


def publish(cfg, directory, jobs):
    import pyarrow as pa
    import pyarrow.parquet as pq

    index = Index(cfg.lexical, cfg.semantic, cfg.chain_cap, cfg.seed)
    filenames = [
        "sft",
        "function_sft",
        "recovery_contexts",
        "dpo",
        "llama_sft",
        "llama_dpo",
        "experts",
        "reflection",
        "hard_negatives",
        "grpo",
        "dev",
        "evaluation",
        "audit",
        "feedback",
        "inspection",
    ]
    out = {name: [] for name in filenames}
    stats, costs, reasons, coverage, difficulty, clusters = (Counter() for _ in range(6))
    reference_coverage = Counter()
    failure_clusters = []
    unique_pairs = set()
    jobs.sort(
        key=lambda j: (
            {"eval": 0, "dev": 1, "train": 2}[j["row"]["task"]["split"]],
            -rank(j)[0]["review"]["score"] if rank(j) else 0,
            j["row"]["id"],
        )
    )
    for job in jobs:
        row = job["row"]
        if cfg.protocol == "planner":
            from .planner import require_task

            require_task(Task(**row["task"]), cfg.prompt)
        costs.update(job.get("cost", {}))
        split = row["task"]["split"]
        if split != "train":
            result = index.add(row, job["embedding"], apply=False)
            if result.get("reason"):
                raise ValueError(f"Held-out contamination: {row['id']} {result}")
            out["dev" if split == "dev" else "evaluation"].append(task_data(row))
            continue
        ranked = rank(job)
        winner = ranked[0] if ranked else None
        trace = Trace.load(winner["trace"]) if winner else None
        result = index.add(row, job["embedding"], trace, apply=cfg.filtering)
        stats["tasks"] += 1
        stats["candidates"] += len(job["candidates"])
        stats["valid_candidates"] += len(ranked)
        for c in job["candidates"]:
            rejected = list(c["review"]["reasons"])
            if result.get("reason"):
                rejected.append(result["reason"])
            elif not rejected and c is not winner:
                rejected.append("best_of_n")
            reasons.update(rejected)
            out["audit"].append(
                {
                    "id": row["id"],
                    "origin": c["origin"],
                    "seed": c["seed"],
                    "score": c["review"]["score"],
                    "reasons": rejected,
                    "version": cfg.version,
                    "source": row.get("source"),
                    "dedup": result,
                }
            )
        out["inspection"].append(
            {
                "task": task_data(row),
                "source": row.get("source"),
                "dedup": result,
                "winner": winner,
                "rejected": None if winner else job["candidates"][0],
            }
        )
        if result.get("reason"):
            stats["duplicates"] += 1
            continue
        out["grpo"].append(task_data(row))
        clusters[result["cluster"]] += 1
        difficulty[int(row.get("difficulty", 0) * 5)] += 1
        stats["stage_" + str(row["task"]["version"])] += 1
        reference_coverage.update(combinations(signature(Trace.load(row["reference"]))))
        for sample in job["policies"]:
            t = Trace.load(sample["trace"])
            cost = sum(n for key, n in job.get("cost", {}).items() if key.endswith("_tokens"))
            feedback = from_trace(t, cost / len(job["policies"]))
            if not sample["review"]["success"]:
                stats["failures"] += 1
                out["hard_negatives"].append({"trace": sample["trace"], "review": sample["review"]})
                if "embedding" in sample:
                    import numpy as np

                    vec = np.asarray(sample["embedding"], dtype=float)
                    if not np.isfinite(vec).all() or not np.linalg.norm(vec):
                        raise ValueError("Invalid failure embedding")
                    vec /= np.linalg.norm(vec)
                    cluster = next((i for i, old in enumerate(failure_clusters) if vec @ old >= 0.9), None)
                    if cluster is None:
                        cluster = len(failure_clusters)
                        failure_clusters.append(vec)
                    feedback.errors[f"cluster_{cluster}"] = 1
            out["feedback"].append(feedback.model_dump())
        if not winner:
            continue
        if not check(row, trace)["hard_pass"]:
            raise ValueError("Unverified export")
        coverage.update(combinations(signature(trace)))
        stats[f"sft_stage_{trace.task.version}"] += 1
        stats["origin_" + winner["origin"]] += 1
        hf, llama = to_sft(row, trace)
        out["sft"].append(hf)
        if cfg.protocol == "planner":
            from .planner import recover

            out["function_sft"].append(function_sft(row, trace)[0])
            for policy in job["policies"]:
                if policy["review"]["success"] or not trace.task.plan_first:
                    continue
                failure = Trace.load(policy["trace"])
                if verify(failure.replay()).success:
                    continue
                after_reset = trace.task.version == 4
                if pair := recover(trace, failure, after_reset=after_reset):
                    idx = pair[1]
                    stats[f"recovery_context_stage_{trace.task.version}"] += 1
                    out["recovery_contexts"].append(
                        {
                            "after_reset": after_reset,
                            "failure": policy["trace"],
                            "index": idx,
                            "error": failure.observations[idx]["error"],
                        }
                    )
                    break
        out["llama_sft"].append(llama)
        out["experts"].append(asdict(trace))
        for pair in job["repairs"]:
            validate_pair(row, pair)
            key = encode([pair["prompt"], pair["chosen"], pair["rejected"]])
            if key in unique_pairs:
                continue
            unique_pairs.add(key)
            hf, llama = to_dpo(pair)
            out["dpo"].append(hf)
            out["llama_dpo"].append(llama)
            mode = repair_mode(pair)
            stats["repair_" + mode] += 1
            stats[f"dpo_stage_{trace.task.version}"] += 1
            out["reflection"].append({**pair, "id": row["id"], "mode": mode})
    for name, items in out.items():
        write(directory / (name + ".jsonl"), items)
    for name in ("grpo", "dev", "evaluation"):
        if out[name]:
            table = pa.Table.from_pylist([verl_row(row, i) for i, row in enumerate(out[name])])
            pq.write_table(table, directory / (name + ".parquet"))
    mapping = json.loads(encode(LLAMA))
    if cfg.protocol == "planner":
        mapping["stock_sft"]["columns"].pop("tools")
    (directory / "dataset_info.json").write_text(encode(mapping))
    stats.update({"retained": len(out["sft"]), "pairs": len(out["dpo"])})
    return {
        "counts": dict(stats),
        "filter_reasons": dict(reasons),
        "cost": dict(costs),
        "coverage": dict(coverage),
        "reference_coverage": dict(reference_coverage),
        "difficulty_bins": dict(difficulty),
        "clusters": dict(clusters),
        "failure_clusters": len(failure_clusters),
        "valid_rate": stats["valid_candidates"] / max(1, stats["candidates"]),
        "duplicate_rate": stats["duplicates"] / max(1, stats["tasks"]),
        "repair_rate": stats["pairs"] / stats["failures"] if stats["failures"] else None,
    }


def release_tasks(directory: Path, split, stages):
    import pyarrow.parquet as pq

    name = {"train": "grpo", "eval": "evaluation", "dev": "dev"}[split] + ".parquet"
    tasks = []
    manifest = json.loads((directory / "manifest.json").read_text())
    if digest(directory / name) != manifest["files"][name]:
        raise ValueError("Data digest mismatch")
    for record in pq.read_table(directory / name).to_pylist():
        row = json.loads(record["extra_info"]["scenario"])
        if record["prompt"] != row["prompt"] or record["reward_model"]["ground_truth"] != row["id"]:
            raise ValueError("Public prompt drift")
        task = Task(**row["task"])
        if manifest.get("protocol") == PLANNER_PROTOCOL:
            from .planner import require_task

            require_task(task, manifest["prompt"])
        elif task.plan_first:
            raise ValueError("Undeclared planner protocol")
        if task.split != split or record["extra_info"]["split"] != split:
            raise ValueError("Split or scenario mismatch")
        if task.version in stages:
            generated = synthesize(task, guided=False)
            expected = task_data(generated)
            # The sampled reference may take a different number of pre-event steps.
            expected["features"]["length"] = row["features"]["length"]
            if encode(expected) != encode(with_plan_defaults(row)):
                raise ValueError("Scenario drift")
            tasks.append(task)
    if len({t.key for t in tasks}) != len(tasks) or {t.version for t in tasks} != set(stages):
        raise ValueError(f"Missing or duplicate {split} tasks for {stages}")
    return tasks


def training_pool(directory: Path, stage):
    tasks = release_tasks(directory, "train", [stage])
    targets = {}
    manifest = json.loads((directory / "manifest.json").read_text())
    if digest(directory / "experts.jsonl") != manifest["files"]["experts.jsonl"]:
        raise ValueError("Expert digest mismatch")
    allowed = {t.key: t for t in tasks}
    for item in lines(directory / "experts.jsonl"):
        trace = Trace.load(item)
        if trace.task.version != stage:
            continue
        if (
            trace.task != allowed.get(trace.task.key)
            or trace.task.key in targets
            or not check(synthesize(trace.task, guided=False), trace)["hard_pass"]
        ):
            raise ValueError("Unexpected offline target")
        targets[trace.task.key] = trace
    return tasks, targets
