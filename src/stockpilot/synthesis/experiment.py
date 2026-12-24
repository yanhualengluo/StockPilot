"""Matched-budget GPU experiments. No sampling from evaluation tasks for training."""

import json
import random
from collections import defaultdict
from statistics import fmean

from ..rl.continual import save
from ..rl.dialogue import action_text, decision_prefix, observation_ids, prompt_ids, supervised
from ..rl.environment import Environment, Task, Trace
from ..rl.sft import MODULES
from .agents import validate_pair
from .export import digest, lines, to_dpo, write
from .quality import check


def schedule(costs, budget, seed):
    """Unbounded exact-sum DP. Never truncate a decision or invent a preference to fill a budget."""
    if budget == 0:
        return []
    if budget < 0 or any(n <= 0 for n in costs):
        raise ValueError("Invalid token budget")
    groups = defaultdict(list)
    for i, n in enumerate(costs):
        groups[n].append(i)
    sizes = sorted(groups)
    rng = random.Random(seed)
    reachable = bytearray(budget + 1)
    reachable[0] = 1
    for total in range(1, budget + 1):
        for n in sizes:
            if n > total:
                break
            if reachable[total - n]:
                reachable[total] = 1
                break
    if not reachable[budget]:
        raise ValueError(
            f"Cannot match {budget} action tokens with complete samples. Available sizes: {sizes}"
        )
    selected = []
    while budget:
        options = [n for n in sizes if n <= budget and reachable[budget - n]]
        size = rng.choices(options, weights=[len(groups[n]) for n in options])[0]
        selected.append(rng.choice(groups[size]))
        budget -= size
    return selected


def preference(tokenizer, pair):
    to_dpo(pair)
    # Match the deployed actor, including the no-thinking prefix on *every* turn.
    prefix = decision_prefix(tokenizer, Trace.load(pair["recovered"]), pair["index"])
    replies = [
        tokenizer.encode(pair[k], add_special_tokens=False) + [tokenizer.eos_token_id]
        for k in ("chosen", "rejected")
    ]
    return prefix, replies


def evaluate_model(model, tokenizer, tasks, action_tokens):
    import torch
    from transformers import GenerationConfig

    model.eval()
    by_stage = defaultdict(list)
    stop = model.generation_config.eos_token_id or tokenizer.eos_token_id
    stop_ids = {stop} if isinstance(stop, int) else set(stop)
    options = GenerationConfig(
        do_sample=False,
        use_cache=True,
        max_new_tokens=action_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=stop,
    )
    with torch.inference_mode():
        for start in range(0, len(tasks), 4):
            group = tasks[start : start + 4]
            traces = [Trace(Task(**row["task"]), [], []) for row in group]
            if any(t.task.split not in ("dev", "eval") for t in traces):
                raise ValueError("Training task in evaluation")
            envs = [Environment(t.task) for t in traces]
            contexts = [list(prompt_ids(tokenizer, env)) for env in envs]
            while live := [i for i, env in enumerate(envs) if not env.done]:
                inputs = tokenizer.pad(
                    {"input_ids": [contexts[i] for i in live]}, padding=True, return_tensors="pt"
                ).to(model.device)
                outputs = model.generate(**inputs, generation_config=options, use_model_defaults=False)
                for i, ids in zip(live, outputs[:, inputs.input_ids.shape[1] :].tolist(), strict=True):
                    end = next((j for j, token in enumerate(ids) if token in stop_ids), len(ids))
                    tokens = ids[: end + 1]
                    raw = action_text(tokenizer, tokens)
                    obs = envs[i].step(raw)
                    traces[i].actions.append(raw)
                    traces[i].observations.append(obs)
                    if not envs[i].done:
                        contexts[i].extend(tokens)
                        contexts[i].extend(
                            observation_ids(tokenizer, obs, tokens[-1] == tokenizer.eos_token_id)
                        )
            for row, trace in zip(group, traces, strict=True):
                by_stage[str(trace.task.version)].append(check(row, trace)["success"])
    return {
        "success": fmean(x for group in by_stage.values() for x in group),
        "stages": {v: fmean(values) for v, values in by_stage.items()},
        "counts": {v: len(values) for v, values in by_stage.items()},
    }


def train_arm(args, directory, output, evaluation, dev):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        local_files_only=True,
    )
    model = get_peft_model(
        base, LoraConfig(r=16, lora_alpha=32, target_modules=MODULES, task_type="CAUSAL_LM")
    )
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    report = {
        "before": evaluate_model(model, tokenizer, evaluation, args.action_tokens),
        "dev_before": evaluate_model(model, tokenizer, dev, args.action_tokens),
    }
    allowed = {r["id"]: r for r in lines(directory / "grpo.jsonl")}
    demos = []
    for item in lines(directory / "experts.jsonl"):
        trace = Trace.load(item)
        if trace.task.split != "train" or not check(allowed[trace.task.key], trace)["hard_pass"]:
            raise ValueError("Unverified SFT input")
        demos.append(supervised(tokenizer, trace))
    pairs = []
    source = args.shared_dpo or directory
    if args.dpo_tokens:
        tasks = {r["id"]: r for r in lines(source / "grpo.jsonl")}
        for p in lines(source / "reflection.jsonl"):
            validate_pair(tasks[p["id"]], p)
            pairs.append(preference(tokenizer, p))

    def tensor(ids):
        return torch.tensor([ids], device=model.device)

    def margin(pair):
        context, replies = pair
        logp = []
        for reply in replies:
            logits = model(input_ids=tensor(context + reply)).logits[:, len(context) - 1 : -1].float()
            logp.append(-torch.nn.functional.cross_entropy(logits[0], tensor(reply)[0], reduction="sum"))
        return logp[0] - logp[1]

    for stage, costs, budget, lr in (
        ("sft", [sum(x != -100 for x in labels) for _, labels in demos], args.sft_tokens, 1e-4),
        ("dpo", [sum(map(len, replies)) for _, replies in pairs], args.dpo_tokens, 5e-6),
    ):
        if not budget:
            continue
        order = schedule(costs, budget, args.seed)
        if stage == "dpo":
            # Freeze post-SFT reference before making any DPO updates.
            model.eval()
            with torch.no_grad():
                reference = {i: margin(pairs[i]).item() for i in sorted(set(order))}
        optimizer = torch.optim.AdamW(params, lr=lr)
        model.train()
        losses, grad_norms = [], []
        for i in order:
            optimizer.zero_grad(set_to_none=True)
            if stage == "sft":
                ids, labels = demos[i]
                loss = model(input_ids=tensor(ids), labels=tensor(labels)).loss
            else:
                loss = -torch.nn.functional.logsigmoid(args.beta * (margin(pairs[i]) - reference[i]))
            if not torch.isfinite(loss):
                raise FloatingPointError(stage)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            grad_norms.append(norm.item())
            optimizer.step()
            losses.append(loss.item())
            print(
                f"{stage} update {len(losses)}/{len(order)} loss={loss.item():.6g} grad_norm={norm.item():.6g}",
                flush=True,
            )
        model.save_pretrained(output / stage)
        report[stage] = {
            "updates": len(order),
            "action_tokens": sum(costs[i] for i in order),
            "loss": fmean(losses),
            "grad_norm": fmean(grad_norms),
            "eval": evaluate_model(model, tokenizer, evaluation, args.action_tokens),
        }
    report["after"] = report["dpo" if args.dpo_tokens else "sft"]["eval"]
    report["gain"] = report["after"]["success"] - report["before"]["success"]
    report["dev_after"] = evaluate_model(model, tokenizer, dev, args.action_tokens)
    write(
        output / "feedback.jsonl",
        (
            {
                "stage": int(v),
                "split": "dev",
                "success": value,
                "trials": report["dev_after"]["counts"][v],
                "gain": value - report["dev_before"]["stages"][v],
            }
            for v, value in report["dev_after"]["stages"].items()
        ),
    )
    return report


def experiment(args):
    if min(args.sft_tokens, args.dpo_tokens) < 0 or not (args.sft_tokens or args.dpo_tokens):
        raise ValueError("Provide a positive budget")
    if not args.model.is_dir():
        raise ValueError("Supply an immutable local HF snapshot")
    files = ("evaluation.jsonl", "dev.jsonl")
    first = args.runs[0]
    for directory in [*args.runs, *([args.shared_dpo] if args.shared_dpo else [])]:
        manifest = json.loads((directory / "manifest.json").read_text())
        if any(digest(directory / name) != value for name, value in manifest["files"].items()):
            raise ValueError("Release drift")
        if any(digest(first / name) != digest(directory / name) for name in files):
            raise ValueError("Evaluation splits differ")
    args.output.mkdir(parents=True, exist_ok=False)
    reports = {}
    for i, directory in enumerate(args.runs):
        manifest = json.loads((directory / "manifest.json").read_text())
        output = args.output / f"arm-{i}"
        output.mkdir()
        result = train_arm(args, directory, output, *(list(lines(first / name)) for name in files))
        reports[str(directory)] = {
            "generation": manifest["metrics"],
            "model": str(args.model.resolve()),
            "seed": args.seed,
            "dpo_source": str(args.shared_dpo or directory) if args.dpo_tokens else None,
            "beta": args.beta,
            "eval_digest": digest(first / files[0]),
            **result,
        }
        save(args.output / "comparison.json", reports)
