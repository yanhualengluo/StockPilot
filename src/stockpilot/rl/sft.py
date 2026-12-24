"""Assistant-only warm start and incremental PEFT adaptation of an immutable parent."""

from pathlib import Path

from .dialogue import supervised
from .environment import PLANNER_PROTOCOL, Trace
from .rewards import verified_target

MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def training_tokens(tokenizer, trace, context=None, *, action_limit=None):
    if verified_target(trace.task, [trace]) is None:
        raise ValueError("Unverified SFT target")
    if action_limit is not None and any(
        len(tokenizer.encode(raw, add_special_tokens=False)) + 1 > action_limit for raw in trace.actions
    ):
        raise ValueError("Planner action and EOS exceed the inference budget")
    if context is None:
        return supervised(tokenizer, trace)
    from ..synthesis.planner import recover

    pair = recover(trace, Trace.load(context["failure"]), after_reset=context.get("after_reset", False))
    if not pair or pair[1] != context["index"]:
        raise ValueError("Invalid recovery context")
    corrected, index = pair
    ids, labels = supervised(tokenizer, corrected, context_only=(index,))
    original = supervised(tokenizer, trace)[1]
    if [x for x in original if x != -100] != [x for x in labels if x != -100]:
        raise ValueError("Correction changed the supervised targets")
    return ids, labels


def train(job, directory: Path):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    cfg = job["config"]
    contexts = cfg.get("recovery_contexts", {})
    planner = cfg.get("sft_release") or cfg.get("data_protocol") == PLANNER_PROTOCOL
    set_seed(job["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}
    )
    if job["adapter"]:
        model = PeftModel.from_pretrained(model, job["adapter"], is_trainable=True)
    else:
        lora = LoraConfig(
            r=cfg["rank"],
            lora_alpha=2 * cfg["rank"],
            target_modules=MODULES,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora)
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["sft_lr"])
    metrics = {
        "updates": 0,
        "action_tokens": 0,
        "input_tokens": 0,
        "recoveries": 0,
        "losses": [],
        "grad_norms": [],
    }
    traces = [Trace.load(row) for row in job["rows"]]
    size = cfg.get("sft_batch", cfg["batch"])
    for i in range(0, len(traces), size):
        group = traces[i : i + size]
        optimizer.zero_grad(set_to_none=True)
        for trace in group:
            context = contexts.get(trace.task.key)
            ids, labels = training_tokens(
                tokenizer, trace, context, action_limit=cfg["action_tokens"] if planner else None
            )
            metrics["recoveries"] += int(context is not None)
            metrics["input_tokens"] += len(ids)
            inputs, targets = (torch.tensor([v], device="cuda") for v in (ids, labels))
            loss = model(input_ids=inputs, labels=targets).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite SFT loss")
            (loss / len(group)).backward()
            metrics["losses"].append(loss.item())
            metrics["action_tokens"] += sum(v != -100 for v in labels)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        metrics["grad_norms"].append(norm.item())
        optimizer.step()
        metrics["updates"] += 1
    model.save_pretrained(directory / "lora_adapter", safe_serialization=True)
    return metrics
