"""Deterministic planning, atomic task checkpoints and a content-addressed release."""

import asyncio
import hashlib
import json
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import httpx

from ..rl.continual import save
from ..rl.credit import seed_for
from ..rl.environment import PLANNER_PROTOCOL, Task, Trace, encode
from .agents import Models, collect
from .evolution import from_trace, plan, read_feedback
from .export import digest, lines, publish
from .graph import synthesize
from .quality import Index, check, critical_steps, document


def source_hash():
    package = Path(__file__).resolve().parent.parent
    files = [
        package / "policy.py",
        package / "catalog.py",
        *sorted((package / "rl").glob("*.py")),
        *sorted((package / "synthesis").glob("*.py")),
    ]
    return hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()


def load_failures(cfg, paths, policy):
    if paths and (not cfg.repair or policy != cfg.endpoints["policy"][1]):
        raise ValueError(
            "Specify the original --failure-policy and serve those exact weights for continuation"
        )
    by_key = defaultdict(list)
    for path in paths:
        for line in lines(path):
            t = Trace.load(line.get("trace", line))
            if t.task.split != "train":
                raise ValueError("Repair requires training rollouts")
            if not check(synthesize(t.task, guided=False), t)["success"]:
                by_key[t.task.key].append(t)
    return by_key


async def produce(
    cfg, root, feedback_paths=(), previous=None, failures=(), policy=None, *, solver_embedding=None
):
    if solver_embedding and (failures or cfg.protocol != "planner"):
        raise ValueError("The solver baseline accepts planner tasks and aggregate feedback only")
    root.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    cache = root / "checkpoints"
    cache.mkdir(exist_ok=True)
    feedback, inputs = [], []
    for path in feedback_paths:
        records = list(read_feedback([path]))
        payload = encode([item.model_dump() for item in records])
        inputs.append(
            {
                "source": str(path),
                "count": len(records),
                "sha256": hashlib.sha256(payload.encode()).hexdigest(),
            }
        )
        feedback.extend(records)
    history = [Task(**r["task"]) for r in lines(previous / "grpo.jsonl")] if previous else []
    imported = load_failures(cfg, failures, policy)
    for group in imported.values():
        if cfg.protocol == "planner":
            from .planner import require_task

            require_task(group[0].task, cfg.prompt)
        elif not group[0].task.spec:
            raise ValueError("Expected extended training scenarios")
    feedback.extend(from_trace(t) for group in imported.values() for t in group)
    rows, strategy = plan(cfg, feedback, history)
    keys = {r["id"] for r in rows}
    for key, group in imported.items():
        if key not in keys:
            row = synthesize(group[0].task, guided=False)
            row["source"] = {"pool": "policy_failure", "model": policy}
            rows.append(row)
    identity = {
        "config": cfg.model_dump(mode="json"),
        "source": source_hash(),
        "strategy": strategy,
        "feedback": inputs,
        "failures": [digest(path) for path in failures],
        "plan": hashlib.sha256(encode(rows).encode()).hexdigest(),
        "solver_embedding": str(solver_embedding.resolve()) if solver_embedding else None,
    }
    version = root / "version.json"
    if version.exists() and encode(json.loads(version.read_text())) != encode(identity):
        raise ValueError("Inputs or code changed. Use another output directory")
    save(version, identity)
    manifest = root / "manifest.json"
    if manifest.exists():
        release = json.loads(manifest.read_text())
        if not all(digest(root / name) == value for name, value in release["files"].items()):
            raise ValueError("Published file changed")
        return release["metrics"]
    semaphore = asyncio.Semaphore(cfg.concurrency)
    queue = asyncio.Queue()
    for row in rows:
        queue.put_nowait(row)

    if solver_embedding:
        import torch
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(solver_embedding, local_files_only=True)
        encoder = AutoModel.from_pretrained(solver_embedding, local_files_only=True).eval()

    async def process(client, row):
        path = cache / (row["id"] + ".json")
        if path.exists():
            return
        models = Models(client, cfg, semaphore)
        if solver_embedding:
            candidates = []
            if row["task"]["split"] == "train":
                trace = Trace.load(row["reference"])
                candidates.append(
                    {
                        "trace": row["reference"],
                        "origin": "verified_solver",
                        "seed": trace.task.seed,
                        "review": check(row, trace),
                    }
                )
            text = tokenizer(document(row), return_tensors="pt")
            with torch.inference_mode():
                vector = encoder(**text).last_hidden_state[0, 0].float().tolist()
            save(
                path,
                {
                    "row": row,
                    "candidates": candidates,
                    "policies": [],
                    "repairs": [],
                    "embedding": vector,
                    "cost": {"embedding_tokens": text.input_ids.numel()},
                },
            )
            return
        if row["task"]["split"] == "train":
            job = await collect(models, row, imported[row["id"]])
            for sample in job["policies"]:
                if not sample["review"]["success"]:
                    ranked = critical_steps(sample["review"])
                    step = ranked[0][0] if ranked else -1
                    sample["embedding"] = await models.embed(
                        encode(
                            {
                                "user": row["prompt"][-1]["content"],
                                "issues": ranked,
                                "action": sample["trace"]["actions"][step],
                                "result": sample["trace"]["observations"][step],
                            }
                        )
                    )
        else:
            job = {"row": row, "candidates": [], "policies": [], "repairs": []}
        for item in [job, *job.get("relabels", [])]:
            item["embedding"] = await models.embed(document(item["row"]))
        job["cost"] = dict(models.cost)
        save(path, job)

    async def worker(client):
        while not queue.empty():
            await process(client, queue.get_nowait())

    async with httpx.AsyncClient(timeout=180.0, trust_env=False) as client:
        async with asyncio.TaskGroup() as group:
            for _ in range(cfg.concurrency):
                group.create_task(worker(client))
        # Match publish()'s cross-split checks. Preserve all benchmark items.
        # Resample only the inventory seed, keeping difficulty and event controls fixed.
        index = Index(cfg.lexical, cfg.semantic, cfg.chain_cap, cfg.seed)
        replacements = {}
        discarded_cost = Counter()
        for pos, row in enumerate(rows):
            task = Task(**row["task"])
            if task.split == "train":
                continue
            candidate = row
            for attempt in range(32):
                file = cache / (candidate["id"] + ".json")
                cached = json.loads(file.read_text())
                if not index.add(candidate, cached["embedding"], apply=False).get("reason"):
                    rows[pos] = candidate
                    if candidate != row:
                        replacements[row["id"]] = candidate["id"]
                    break
                if task.split != "dev":
                    raise ValueError("Benchmark contamination")
                discarded_cost.update(cached["cost"])
                seed = seed_for(task.key, "resample", attempt)
                candidate = synthesize(replace(task, seed=seed), guided=False)
                await process(client, candidate)
            else:
                raise ValueError(f"Cannot separate development and evaluation for {task.key}")
    jobs = []
    for row in rows:
        job = json.loads((cache / (row["id"] + ".json")).read_text())
        if job["row"] != row:
            raise ValueError("Checkpoint drift")
        jobs.append(job)
        for other in job.get("relabels", []):
            if other["row"]["id"] not in keys:
                keys.add(other["row"]["id"])
                jobs.append(other)
    metrics = publish(cfg, root, jobs)
    if cfg.protocol == "planner" and any(not metrics["counts"].get(f"stage_{v}") for v in cfg.stages):
        raise ValueError(
            "Planner release lost a requested stage after filtering. Increase families or inspect audit.jsonl."
        )
    metrics["cost"] = dict(Counter(metrics["cost"]) + discarded_cost)
    metrics["dev_replacements"] = replacements
    metrics["seconds_this_invocation"] = time.monotonic() - start
    files = {
        p.name: digest(p)
        for p in sorted(root.iterdir())
        if p.is_file() and p.suffix in (".jsonl", ".json", ".parquet") and p != manifest
    }
    protocol = PLANNER_PROTOCOL if cfg.protocol == "planner" else "extended"
    save(
        manifest,
        {
            "version": cfg.version,
            "protocol": protocol,
            "prompt": cfg.prompt,
            "source": identity["source"],
            "files": files,
            "metrics": metrics,
        },
    )
    return metrics
