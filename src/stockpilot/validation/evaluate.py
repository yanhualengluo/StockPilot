"""Identical action budget, observations, greedy sampling and scorer across all policies."""

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from ..rl.dialogue import action_text, observation_ids, prompt_ids
from ..rl.environment import Environment, Task, Trace, encode
from ..synthesis.export import digest, lines, write
from ..synthesis.quality import check
from .codec import decode


def verify_protocol(protocol, design, run, models):
    """Bind the final run to the declared checkpoint identities and training schedule."""
    plan = json.loads(protocol.read_text())
    seeds = design["seeds"]
    expected = {"base", "v7", *(f"{arm}{s}" for s in seeds for arm in ("expr", "native"))}
    if (
        plan["seeds"] != seeds
        or plan["controls"] != design["baselines"]
        or any(plan["criterion"][k] != v for k, v in design["criterion"].items())
        or set(models) != expected
        or models["base"] is not None
        or run["arms"]["v7"] != plan["v7_sha256"]
        or run["design"] != plan["study_digest"]
        or digest(Path(run["model"]) / "model.safetensors") != plan["base_sha256"]
        or plan["action_tokens"] != run["budget"]
        or plan["temperature"] != run["temperature"]
        or len(set(run["arms"].values())) != len(expected)
    ):
        raise ValueError("Unexpected study, checkpoint or decoding settings")
    training = {}
    for seed in seeds:
        for arm, codec in (("expr", "expr"), ("native", "plain")):
            key = f"{arm}{seed}"
            path = models[key]
            config = json.loads((path.parent / "train.json").read_text())
            metrics = list(lines(path.parent / "metrics.jsonl"))
            if (
                config["seed"] != seed
                or config["codec"] != codec
                or config["design"] != run["design"]
                or Path(config["model"]).resolve() != Path(run["model"])
                or any(config[k] != plan["training"][k] for k in ("lr", "epochs", "batch", "limit"))
                or path.name != f"epoch{config['epochs']}"
                or len(metrics) != plan["training"]["updates"]
                or any(
                    row["step"] != i or not math.isfinite(row["loss"] + row["grad"])
                    for i, row in enumerate(metrics, 1)
                )
            ):
                raise ValueError(f"Mismatch in {key}")
            training[key] = {
                "updates": len(metrics),
                "micro_tokens": config.get("micro_tokens", 3600),
                "action_tokens": metrics[-1]["action_tokens"],
                "path": str(path),
                "log_sha256": digest(path.parent / "metrics.jsonl"),
            }
    run.update(protocol=digest(protocol), training=training)


def evaluate(llm, tokenizer, rows, budget, adapter):
    from vllm import SamplingParams

    params = SamplingParams(
        temperature=0,
        max_tokens=budget,
        seed=123,
        detokenize=False,
        stop_token_ids=[tokenizer.eos_token_id, tokenizer.pad_token_id],
    )
    envs = [Environment(Task(**r["task"])) for r in rows]
    traces = [Trace(e.task, [], []) for e in envs]
    contexts = [list(prompt_ids(tokenizer, e)) for e in envs]
    generated = [[] for r in rows]
    while live := [i for i, e in enumerate(envs) if not e.done]:
        prompts = [{"prompt_token_ids": contexts[i]} for i in live]
        outputs = llm.generate(prompts, params, lora_request=adapter, use_tqdm=False)
        for i, out in zip(live, outputs, strict=True):
            ids = list(out.outputs[0].token_ids)
            if not ids or len(ids) > budget:
                raise ValueError("Bad generation length")
            text = action_text(tokenizer, ids)
            raw = decode(text)
            obs = envs[i].step(raw)
            traces[i].actions.append(raw)
            traces[i].observations.append(obs)
            generated[i].append({"text": text, "tokens": len(ids)})
            if not envs[i].done:
                contexts[i].extend(ids)
                contexts[i].extend(observation_ids(tokenizer, obs, ids[-1] == tokenizer.eos_token_id))
    for row, t, g in zip(rows, traces, generated, strict=True):
        judgment = check(row, t)
        yield {
            "id": t.task.key,
            "stage": t.task.version,
            "family": row["family"],
            "success": judgment["success"],
            "hard_pass": judgment["hard_pass"],
            "reasons": judgment["reasons"],
            "rules": judgment["rules"],
            "trace": asdict(t),
            "generated": g,
        }


def main(a):
    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    design = json.loads((a.study / "design.json").read_text())
    path = a.study / (a.split + ".jsonl")
    if digest(path) != design["files"][path.name]:
        raise ValueError("Split digest mismatch")
    models = {
        name: Path(item) if item != "base" else None for name, item in (s.split("=", 1) for s in a.arms)
    }
    if len(models) != len(a.arms):
        raise ValueError("Duplicate arm")
    fingerprint = {
        name: digest(p / "adapter_model.safetensors") if p else "base" for name, p in models.items()
    }
    run = {
        "model": str(a.model.resolve()),
        "split": a.split,
        "tasks": digest(path),
        "arms": fingerprint,
        "design": digest(a.study / "design.json"),
        "decode": "integer expressions on model-supplied literals only",
        "budget": design["budget"],
        "temperature": 0,
    }
    if a.split == "eval":
        verify_protocol(a.protocol, design, run, models)
    a.output.mkdir(exist_ok=True, parents=True)
    meta = a.output / "run.json"
    if not meta.exists() and any(a.output.glob("*.jsonl")):
        raise ValueError("Cannot attribute previous outputs")
    if meta.exists() and json.loads(meta.read_text()) != run:
        raise ValueError("Run config drift")
    meta.write_text(encode(run))
    rows = list(lines(path))
    if len(rows) != design[a.split] or any(r["task"]["split"] != a.split for r in rows):
        raise ValueError("Split mismatch")
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    llm = LLM(
        model=str(a.model),
        dtype="bfloat16",
        gpu_memory_utilization=a.memory,
        enable_lora=True,
        max_lora_rank=16,
        max_loras=1,
        max_cpu_loras=8,
        enable_prefix_caching=True,
        enforce_eager=True,
        max_model_len=8192,
        max_num_seqs=96,
        max_num_batched_tokens=8192,
        generation_config="vllm",
        disable_log_stats=True,
        seed=123,
    )
    for i, (name, folder) in enumerate(models.items(), 1):
        output = a.output / (name + ".jsonl")
        evidence = a.output / (name + ".digest.json")
        if evidence.exists():
            if json.loads(evidence.read_text()) != {
                "adapter": fingerprint[name],
                "predictions": digest(output),
            }:
                raise ValueError(f"Saved predictions changed for {name}")
            continue
        adapter = LoRARequest(name, i, str(folder.resolve())) if folder else None
        result = list(evaluate(llm, tok, rows, design["budget"], adapter))
        write(output, result)
        temporary = evidence.with_suffix(".part")
        temporary.write_text(encode({"adapter": fingerprint[name], "predictions": digest(output)}))
        temporary.replace(evidence)
        if a.split == "eval":
            print(f"Completed {name} ({len(result)} tasks)", flush=True)
            continue
        print(
            name,
            Counter(x["stage"] for x in result if x["success"]),
            "clean",
            sum(x["hard_pass"] for x in result),
            "errors",
            Counter(k for x in result for k in x["reasons"]),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--split", choices=["dev", "eval"], default="dev")
    p.add_argument("--protocol", type=Path, default=Path("results/validation/protocol.json"))
    p.add_argument("--memory", type=float, default=0.48)
    p.add_argument("arms", nargs="+")
    main(p.parse_args())
