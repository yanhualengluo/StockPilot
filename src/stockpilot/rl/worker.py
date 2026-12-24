"""One GPU, one PEFT model. The optional LoRA path shares the frozen task verifier."""

from contextlib import contextmanager
from dataclasses import asdict
from statistics import fmean

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage, kl_penalty, register_adv_est

from .agent import StockLoop
from .credit import decision_feedback, process_credit, seed_for, token_credit
from .environment import Task, encode
from .rewards import Reward, misjudged, verify
from .routing import K, filter_updates
from .sft import MODULES


@register_adv_est("stockpilot")
def stock_advantage(token_level_rewards, response_mask, index, reward_baselines, config=None):
    outcome, _ = compute_grpo_outcome_advantage(token_level_rewards, response_mask, index)
    final = (outcome + reward_baselines) * response_mask
    if not torch.isfinite(final).all():
        raise FloatingPointError("Invalid advantage")
    return final, final.clone()


def batches(job):
    cfg = job["config"]
    tasks = [Task(**row) for row in job["rows"]]
    if cfg["gpus"] != 1 or cfg["tp"] != 1 or job["mode"] != "rl":
        raise ValueError("Expected a single-device RL job")
    if not tasks or any(t.split != "train" for t in tasks) or len(set(tasks)) != len(tasks):
        raise ValueError("Expected unique training tasks")
    for start in range(0, len(tasks), cfg["batch"]):
        yield tasks[start : start + cfg["batch"]]


def log_probs(model, row):
    """Score only the positions predicting generated action tokens, including EOS."""
    response, prompt = row["response"], row["prompt"]
    ids = torch.tensor([prompt + response.ids], device=model.device)
    positions = torch.tensor(response.mask, device=model.device).nonzero().flatten() + len(prompt)
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=positions - 1).logits[0]
    return -torch.nn.functional.cross_entropy(logits.float(), ids[0, positions], reduction="none")


@contextmanager
def reference(model):
    if "reference" in model.peft_config:
        model.set_adapter("reference")
        try:
            yield
        finally:
            model.set_adapter("default")
    else:
        with model.disable_adapter():
            yield


def update(loop, rows, rule, opt, seed):
    cfg, model = loop.cfg, loop.model
    mode, options = cfg["credit"], cfg["cf"]
    local, used = [[] for _ in rows], 0
    if mode == "counterfactual" or options["match_budget"]:
        for i, row in enumerate(rows):
            credit, count = loop.forks(row, rule, seed_for(seed, i))
            used += count
            if mode == "counterfactual":
                local[i] = credit
    if mode == "process":
        local = [process_credit(row["trace"].task, row["steps"]) for row in rows]
    cases = [verify(row["trace"].replay()) for row in rows]
    scores = [rule.score(case) for case in cases]
    unreliable = [
        (cfg["evolution"] == "governed" or mode == "decision") and misjudged(rule, c) for c in cases
    ]
    if mode == "decision":
        scores, local = decision_feedback(rows, scores, cases)
    if not options["weight"]:
        local = [[] for _ in rows]
    keep, dropped = filter_updates(scores, local, unreliable)
    stats = {
        "excluded": {rows[i]["trace"].task.key: reason for i, reason in dropped.items()},
        "fork_tokens": used,
    }
    if not keep:
        return stats
    batch = [rows[i] for i in keep]
    credit = [local[i] for i in keep]
    mask = pad_sequence([torch.tensor(r["response"].mask) for r in batch], batch_first=True)
    outcomes = torch.tensor([scores[i] for i in keep], dtype=torch.float32)[:, None]
    groups = np.arange(len(batch)) // K
    adv, _ = stock_advantage(outcomes, mask, groups, token_credit(credit, mask, options["weight"]))
    with torch.no_grad(), reference(model):
        ref = [log_probs(model, row) for row in batch]
    opt.zero_grad(set_to_none=True)
    model.train()
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.eval()
    loss_sum = kl_sum = 0.0
    total = int(mask.sum())
    for i, row in enumerate(batch):
        lp = log_probs(model, row)
        a = adv[i, mask[i].bool()].to(lp.device)
        # One on-policy step. The clipped surrogate has ratio one at the sampled policy.
        ratio = (lp - lp.detach()).exp()
        scale = len(batch) * len(lp) if mode == "decision" else total
        policy_loss = -(ratio * a).sum() / scale
        kl = kl_penalty(lp, ref[i], kl_penalty="low_var_kl").sum() / scale
        loss = policy_loss + cfg["kl"] * kl
        if not torch.isfinite(loss):
            raise FloatingPointError("Invalid on-policy objective")
        loss.backward()
        loss_sum += policy_loss.item()
        kl_sum += kl.item()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return dict(
        stats,
        kl=kl_sum,
        policy_loss=loss_sum,
        grad_norm=norm.item(),
        action_tokens=total,
        credited_steps=sum(map(len, credit)),
        nonzero_steps=sum(x != 0 for r in credit for _, _, x in r),
        abs_credit=sum(abs(x) for r in credit for _, _, x in r),
        credit=credit,
        tasks=[r["trace"].task.key for r in batch[::K]],
        entropy=fmean(h for r in batch for h in r["trace"].entropy),
    )


def launch(job, directory):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    plans = list(batches(job))
    cfg = job["config"]
    set_seed(job["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], padding_side="left")
    base = AutoModelForCausalLM.from_pretrained(
        cfg["model"], dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}
    )
    if job["adapter"]:
        model = PeftModel.from_pretrained(base, job["adapter"], is_trainable=True)
        model.load_adapter(job["adapter"], adapter_name="reference", is_trainable=False)
        model.set_adapter("default")
    else:
        model = get_peft_model(
            base,
            LoraConfig(
                r=cfg["rank"],
                lora_alpha=2 * cfg["rank"],
                task_type="CAUSAL_LM",
                target_modules=MODULES,
                bias="none",
            ),
        )
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["rl_lr"])
    loop = StockLoop(model, tokenizer, cfg)
    rule = Reward.load(job["reward"])
    costs = {"generated": 0, "steps": [], "reference": job["adapter"] or "base"}
    with (directory / "traces.jsonl").open("x") as stream:
        for step, tasks in enumerate(plans, 1):
            records = [r for task in tasks for r in loop.group(task, seed_for(job["seed"], task.key))]
            for row in records:
                trace = row["trace"]
                stream.write(encode(asdict(trace)) + "\n")
                costs["generated"] += len(trace.entropy)
            stream.flush()
            stats = update(loop, records, rule, opt, seed_for(job["seed"], step))
            costs["steps"].append(stats)
            print(f"LoRA GRPO {step}/{len(plans)}", flush=True)
    if any("policy_loss" in s for s in costs["steps"]):
        model.save_pretrained(
            directory / "lora_adapter", selected_adapters=["default"], safe_serialization=True
        )
    (directory / "metrics.json").write_text(encode(costs))
