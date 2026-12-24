"""Single-device on-policy GRPO at a shared, observable planning decision."""

import json
from copy import copy
from pathlib import Path

from .credit import seed_for
from .dialogue import action_text, observation_ids, prompt_ids
from .environment import Environment, Task, encode, parse
from .rewards import cost
from .routing import K
from .teacher import train_tasks


def ready(env):
    """Select by observations so far, including any required revalidation."""
    s = env.state
    return (
        env.task.plan_first
        and not env.done
        and s.queried
        and s.checked
        and not s.stale
        and not s.proposal
        and not s.plan
        and ("replan" not in env.contract.tools or s.recovered)
    )


def quote_scores(env, actions):
    """One-step rewards. No optimal allocation, future events or later continuation."""
    if not ready(env) or len(actions) != K:
        raise ValueError("Expected one complete group at a planning decision")
    preview = copy(env)
    preview.events = ()
    prices = []
    for raw in actions:
        action = parse(raw)
        preview.state = env.snapshot()
        if action.get("tool") != "plan" or not preview._execute(action).get("plan_accepted"):
            prices.append(None)
        else:
            prices.append(cost(env, action["allocations"]) if "efficiency" in env.contract.rewards else 1)
    lowest = min((p for p in prices if p is not None), default=0)
    return [0.0 if p is None else 0.5 + 0.5 * lowest / p for p in prices]


def training_requests(job):
    cfg = job["config"]
    tasks = [Task(**row) for row in job["rows"]]
    if (
        job["mode"] != "rl"
        or cfg["method"] != "grpo"
        or cfg["gpus"] != 1
        or not tasks
        or len(set(tasks)) != len(tasks)
        or not set(tasks) <= set(train_tasks(cfg, 3, 4))
        or not all(t.plan_first for t in tasks)
    ):
        raise ValueError("Expected distinct, routed planning tasks from the training partition")
    return tasks


def audit_groups(job, path, metrics):
    """Reproduce the observations, remaining budgets and all branch rewards."""
    tasks = training_requests(job)
    updates, excluded = 0, {}
    for t, line in zip(tasks, path.read_text().splitlines(), strict=True):
        row = json.loads(line)
        env = Environment(t)
        for raw, obs in row["prefix"]:
            if ready(env) or encode(env.step(raw)) != encode(obs):
                raise ValueError(f"Invalid sampled prefix for {t.key}")
        if row["key"] != t.key or row["remaining"] != env.contract.turns - env.state.turn:
            raise ValueError("Branch task or budget mismatch")
        if not ready(env):
            if not env.done or "actions" in row:
                raise ValueError("Incomplete decision evidence")
            excluded[t.key] = "unreached"
            continue
        scores = quote_scores(env, row["actions"])
        if row["scores"] != scores:
            raise ValueError(f"Branch score drift for {t.key}")
        if min(scores) == max(scores):
            excluded[t.key] = "no_signal"
        else:
            if not row["grad_norm"] > 0:
                raise ValueError("Missing gradient")
            updates += 1
    if updates != metrics["updates"] or excluded != metrics["excluded"]:
        raise ValueError("Branch update count mismatch")


def train(job, root):
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage, kl_penalty

    tasks = training_requests(job)
    cfg = job["config"]
    set_seed(job["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    base = AutoModelForCausalLM.from_pretrained(
        cfg["model"], dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}
    )
    model = PeftModel.from_pretrained(base, job["adapter"], is_trainable=True)
    model.load_adapter(job["adapter"], adapter_name="reference", is_trainable=False)
    model.set_adapter("default")
    model.eval()  # the policy sampled and scored must not differ by dropout
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["rl_lr"])
    eos = base.generation_config.eos_token_id
    stop = {eos} if isinstance(eos, int) else set(eos)
    options = GenerationConfig(
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        eos_token_id=eos,
        pad_token_id=tokenizer.pad_token_id,
        max_new_tokens=cfg["action_tokens"],
    )

    @torch.no_grad()
    def sample(context, n):
        ids = torch.tensor([context], device=model.device)
        seqs = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            generation_config=options,
            num_return_sequences=n,
            use_model_defaults=False,
        )
        rows = []
        for ids in seqs[:, len(context) :].tolist():
            end = next((i + 1 for i, token in enumerate(ids) if token in stop), len(ids))
            rows.append(ids[:end])
        return rows

    def logp(context, tokens):
        # Every loss position predicts a sampled action token. Prompt and
        # environment observations participate only as conditioning context.
        ids = torch.tensor([context + tokens], device=model.device)
        logits = model(ids, use_cache=False, logits_to_keep=len(tokens) + 1).logits[0, :-1]
        return -torch.nn.functional.cross_entropy(logits.float(), ids[0, -len(tokens) :], reduction="none")

    metrics = {"updates": 0, "generated": 0, "action_tokens": 0, "excluded": {}}
    with (root / "groups.jsonl").open("x") as stream:
        for i, task in enumerate(tasks, 1):
            set_seed(seed_for(job["seed"], task.key, "branch"))
            env = Environment(task)
            context = list(prompt_ids(tokenizer, env))
            prefix = []
            while not env.done and not ready(env):
                (ids,) = sample(context, 1)
                raw = action_text(tokenizer, ids)
                obs = env.step(raw)
                prefix.append([raw, obs])
                metrics["generated"] += len(ids)
                context.extend(ids)
                context.extend(observation_ids(tokenizer, obs, ids[-1] == tokenizer.eos_token_id))
            record = {"key": task.key, "prefix": prefix, "remaining": env.contract.turns - env.state.turn}
            if not ready(env):
                metrics["excluded"][task.key] = "unreached"
            else:
                groups = sample(context, K)
                draws = [action_text(tokenizer, ids) for ids in groups]
                scores = quote_scores(env, draws)
                record.update(actions=draws, scores=scores)
                count = sum(map(len, groups))
                metrics["generated"] += count
                if min(scores) == max(scores):
                    metrics["excluded"][task.key] = "no_signal"
                else:
                    rewards = torch.tensor(scores, device=model.device)[:, None]
                    advantages, _ = compute_grpo_outcome_advantage(
                        rewards, torch.ones_like(rewards), np.zeros(K, dtype=int)
                    )
                    model.set_adapter("reference")
                    with torch.no_grad():
                        reference = [logp(context, ids) for ids in groups]
                    model.set_adapter("default")
                    opt.zero_grad(set_to_none=True)
                    divergences = []
                    for ids, ref, adv in zip(groups, reference, advantages, strict=True):
                        lp = logp(context, ids)
                        # One update per fresh group. At the sampling policy the
                        # clipped surrogate has this exact log-likelihood gradient.
                        kl = kl_penalty(lp, ref, kl_penalty="low_var_kl").mean()
                        loss = (-adv.item() * lp.mean() + cfg["kl"] * kl) / K
                        if not torch.isfinite(loss):
                            raise FloatingPointError("Invalid action loss")
                        loss.backward()
                        divergences.append(kl.item())
                    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                    opt.step()
                    record.update(grad_norm=norm.item(), kl=sum(divergences) / K)
                    metrics["updates"] += 1
                    metrics["action_tokens"] += count
            stream.write(encode(record) + "\n")
            stream.flush()
            print(f"Branch group {i}/{len(tasks)}, updates {metrics['updates']}", flush=True)
    if metrics["updates"]:
        model.save_pretrained(root / "lora_adapter", selected_adapters=["default"], safe_serialization=True)
    (root / "metrics.json").write_text(encode(metrics))


if __name__ == "__main__":
    import sys

    directory = Path(sys.argv[1])
    train(json.loads((directory / "job.json").read_text()), directory)
