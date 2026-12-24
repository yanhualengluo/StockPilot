"""Inference-only teacher. No actor, optimizer, reference weights or live stock database."""

import hashlib
import json
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from .credit import seed_for
from .dialogue import action_text, observation_ids, prompt_ids
from .environment import Environment, Trace, encode, scenario_task
from .rewards import verified_target


def train_tasks(cfg, number, stage):
    seed = seed_for(cfg["seed"], number)
    if cfg.get("data"):
        from ..synthesis.export import digest, release_tasks

        release = Path(cfg["data"])
        if digest(release / "manifest.json") != cfg["manifest"]:
            raise ValueError("Upstream release changed")
        tasks = release_tasks(release, "train", [stage])
        return sorted(tasks, key=lambda t: seed_for(seed, t.key))[: cfg["tasks"]]
    if stage > 1 and cfg.get("rehearse_previous"):
        # Pair the new contract with its predecessor, without dropping a scenario
        # family (e.g. rotating events) by taking only even indices of a stage.
        return [scenario_task(cfg, "train", stage - i % 2, seed, i // 2) for i in range(cfg["tasks"])]
    return [scenario_task(cfg, "train", stage, seed, i) for i in range(cfg["tasks"])]


def warmup_tasks(cfg, number=0, stage=1):
    """Introduce new tool contracts on separate training tasks, within the SFT budget."""
    if cfg["method"] == "grpo" or number % cfg.get("rounds_per_stage", 1):
        return []
    count = cfg.get("cold_start_tasks" if stage == 1 else "stage_warmup_tasks", 0)
    seed = seed_for(seed_for(cfg["seed"], number), "cold-start")
    return [scenario_task(cfg, "train", stage, seed, i) for i in range(min(cfg["sft_tasks"], count))]


def generate(cfg, tasks):
    from vllm import LLM, SamplingParams

    if not tasks or any(t.split != "train" for t in tasks):
        raise ValueError("Teacher must never see held-out tasks")
    engine = LLM(
        model=cfg["teacher"],
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=4864,
        gpu_memory_utilization=cfg.get("teacher_memory", 0.88),
        enable_prefix_caching=True,
        max_num_seqs=64,
        max_num_batched_tokens=4096,
        seed=cfg["seed"],
        generation_config="vllm",
    )
    tokenizer = engine.get_tokenizer()
    repeats = cfg["teacher_samples"]
    for start in range(0, len(tasks), 64):
        traces = [Trace(t, [], []) for t in tasks[start : start + 64] for _ in range(repeats)]
        envs = [Environment(t.task) for t in traces]
        contexts = [list(prompt_ids(tokenizer, env)) for env in envs]
        generated = [0] * len(traces)
        while live := [i for i, env in enumerate(envs) if not env.done]:
            params = [
                SamplingParams(
                    temperature=0.8,
                    top_p=0.95,
                    max_tokens=cfg["action_tokens"],
                    seed=seed_for(
                        cfg["seed"], "teacher", traces[i].task.key, i % repeats, envs[i].state.turn
                    ),
                )
                for i in live
            ]
            outputs = engine.generate(
                [{"prompt_token_ids": contexts[i]} for i in live], params, use_tqdm=False
            )
            for i, result in zip(live, outputs, strict=True):
                tokens = list(result.outputs[0].token_ids)
                generated[i] += len(tokens)
                raw = action_text(tokenizer, tokens)
                obs = envs[i].step(raw)
                traces[i].actions.append(raw)
                traces[i].observations.append(obs)
                if not envs[i].done:
                    contexts[i].extend(tokens)
                    contexts[i].extend(observation_ids(tokenizer, obs, tokens[-1] == tokenizer.eos_token_id))
        yield from zip(traces, generated, strict=True)


def signature(cfg, tasks):
    src = Path(__file__).parent
    files = [
        src / name for name in ("teacher.py", "environment.py", "prompts.py", "credit.py", "dialogue.py")
    ]
    files += [src.parent / "policy.py", src.parent / "catalog.py"]
    model = Path(cfg["teacher"])
    files += [model / name for name in ("config.json", "tokenizer_config.json", "manifest.json")]
    identity = {
        "model": str(model.resolve()),
        "tasks": [(t.key, t.prompt) for t in tasks],
        "samples": cfg["teacher_samples"],
        "seed": cfg["seed"],
        "tokens": cfg["action_tokens"],
        "sources": [hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.exists()],
    }
    return hashlib.sha256(encode(identity).encode()).hexdigest()


def prepare(cfg, folder):
    """A frozen teacher can be sampled once and shared across arms. Never cache policy rollouts."""
    folder.mkdir(parents=True, exist_ok=True)
    stages = [s for s in cfg["stages"] for _ in range(cfg["rounds_per_stage"])]
    tasks = [t for n, s in enumerate(stages) for t in warmup_tasks(cfg, n, s) + train_tasks(cfg, n, s)]
    stamp = signature(cfg, tasks)
    manifest = folder / "teacher.json"
    path = folder / "teacher.jsonl"
    if manifest.exists():
        entry = json.loads(manifest.read_text())
        if entry["signature"] != stamp or entry["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("Teacher cache mismatch, use a fresh output directory")
    else:
        now = time.monotonic()
        tmp = folder / "teacher.tmp"
        with tmp.open("w") as log:
            for n, (trace, tokens) in enumerate(generate(cfg, tasks), 1):
                log.write(encode({"trace": asdict(trace), "tokens": tokens}) + "\n")
                if n % 64 == 0:
                    log.flush()
                    print(f"teacher: {n}/{len(tasks) * cfg['teacher_samples']}", flush=True)
        tmp.replace(path)
        entry = {
            "signature": stamp,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "seconds": time.monotonic() - now,
        }
        tmp = manifest.with_suffix(".part")
        tmp.write_text(encode(entry))
        tmp.replace(manifest)
    records = defaultdict(list)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for task, row in zip((t for t in tasks for _ in range(cfg["teacher_samples"])), rows, strict=True):
        trace = Trace.load(row["trace"])
        if trace.task != task:
            raise ValueError("Mismatched teacher task")
        records[task.key].append((trace, row["tokens"]))
    return records, entry


def verified_teachers(tasks, records):
    targets, accepted, tokens, count = {}, 0, 0, 0
    for task in tasks:
        attempts = records[task.key]
        valid = []
        for trace, generated in attempts:
            tokens += generated
            count += 1
            if verified_target(task, [trace]) is not None:
                valid.append(trace)
        accepted += len(valid)
        if valid:
            targets[task.key] = verified_target(task, valid)
    return targets, {
        "generated": count,
        "valid": accepted,
        "rejected": count - accepted,
        "verified_tasks": len(targets),
        "tokens": tokens,
    }
