"""Immutable evaluation criteria and query-weighted cumulative checkpoint gates."""

from statistics import fmean

from .rewards import FROZEN, misjudged, verify


def evaluate(traces, stage, rule=None):
    if not traces or len({t.task.key for t in traces}) != len(traces):
        raise ValueError("Missing or duplicate evaluation rows")
    splits = {t.task.split for t in traces}
    if splits not in ({"eval"}, {"dev"}):
        raise ValueError("Only held-out data can enter evaluation")
    if rule is not None and splits != {"dev"}:
        raise ValueError("No reward development on the frozen benchmark")
    rows, events = [], {}
    planning = {"tasks": 0, "proposed": 0, "valid": 0, "drafted": 0, "submitted": 0, "solved": 0}
    for trace in traces:
        env = trace.replay()
        case = verify(env)
        rows.append((trace.task, case))
        if trace.task.plan_first and trace.task.version == stage:
            # A plan accepted in the same observation as a disruption is already obsolete.
            last_change = max((i for i, obs in enumerate(trace.observations, 1) if "event" in obs), default=0)
            planning["tasks"] += 1
            planning["proposed"] += int("plan" in env.state.calls[last_change:])
            planning["valid"] += int(env.state.proposal is not None)
            planning["drafted"] += int(env.feasible())
            planning["submitted"] += int(env.state.answer is not None)
            planning["solved"] += int(case.success)
        for event in env.events:
            if trace.task.version != 4 or event.kind == "timeout":
                continue
            summary = events.setdefault(
                event.kind, {"tasks": 0, "triggered": 0, "rechecked": 0, "feasible": 0, "solved": 0}
            )
            summary["tasks"] += 1
            summary["triggered"] += int(event.turn <= env.state.turn)
            summary["rechecked"] += int(case.terms["recovery"])
            summary["feasible"] += int(bool(case.terms["recovery"]) and env.feasible())
            summary["solved"] += int(case.success)
    new = [j for t, j in rows if t.version == stage]
    old = [j for t, j in rows if t.version < stage]
    recoveries = [j.recovered for _, j in rows if j.recovered is not None]
    scores = [FROZEN.score(j) for _, j in rows]
    report = {
        "tasks": len(rows),
        "new_tasks": len(new),
        "solved": sum(j.success for _, j in rows),
        "new_solved": sum(j.success for j in new),
        "events": events,
        "success": fmean(j.success for _, j in rows),
        "new_success": fmean(j.success for j in new),
        "new_reward": fmean(map(FROZEN.score, new)),
        "retained_reward": fmean(map(FROZEN.score, old)) if old else None,
        "cumulative_reward": fmean(scores),
        "recovery": fmean(recoveries) if recoveries else None,
        "calls_per_task": fmean(j.calls for _, j in rows),
        "successes_per_call": sum(j.success for _, j in rows) / sum(j.calls for _, j in rows),
        "accepted_call_rate": 1 - sum(j.rejections for _, j in rows) / sum(j.calls for _, j in rows),
        "retained_solved": sorted(t.key for t, j in rows if t.version < stage and j.success),
        "slices": {
            str(v): fmean(FROZEN.score(j) for t, j in rows if t.version == v)
            for v in sorted({t.version for t, _ in rows})
        },
    }
    if planning["tasks"]:
        report["new_planning"] = planning
    if rule is not None:
        report["misjudgment_rate"] = fmean(misjudged(rule, j) for _, j in rows)
    return report


def admission(parent, candidate, stage, gate):
    solved = set(parent["retained_solved"])
    lost = sorted(solved.difference(candidate["retained_solved"]))
    forgetting = len(lost) / len(solved) if solved else 0.0
    drops = {v: score - candidate["slices"][v] for v, score in parent["slices"].items() if int(v) < stage}
    checks = {
        "minimum": candidate["new_success"] >= gate.get("min_new_success", 0),
        "success": parent["new_success"] - candidate["new_success"] <= gate["max_success_drop"],
        "adaptation": candidate["new_reward"] - parent["new_reward"] >= gate["min_new_gain"],
        "retention": all(drop <= gate["max_slice_drop"] for drop in drops.values()),
        "forgetting": forgetting <= gate["max_forgetting"],
        "cumulative": candidate["cumulative_reward"] - parent["cumulative_reward"]
        >= gate["min_cumulative_gain"],
    }
    return {
        "accepted": all(checks.values()),
        "checks": checks,
        "lost": lost,
        "forgetting_rate": forgetting,
        "slice_drops": drops,
    }


def batched_rollout(job, directory):
    """Single-GPU scouting and held-out evaluation using exported PEFT weights."""
    from dataclasses import asdict

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

    from .dialogue import action_text, observation_ids, prompt_ids
    from .environment import Environment, Task, Trace, encode
    from .routing import K

    cfg = job["config"]
    scout = job["mode"] == "scout"
    tasks = [Task(**row) for row in job["rows"]]
    splits = {"dev", "eval"} if job["mode"] == "eval" else {"train"}
    if not tasks or any(t.split not in splits for t in tasks):
        raise ValueError("Split violation")
    if scout:
        tasks = [task for task in tasks for _ in range(K)]
    set_seed(job["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}
    )
    if job["adapter"]:
        model = PeftModel.from_pretrained(model, job["adapter"])
    model.eval()
    stop = model.generation_config.eos_token_id
    stop_ids = {stop} if isinstance(stop, int) else set(stop)
    options = GenerationConfig(
        do_sample=scout,
        top_k=0 if scout else 50,
        max_new_tokens=cfg["action_tokens"],
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=stop,
    )
    generated = 0
    size = cfg["scout_batch"] if scout else cfg["eval_batch"]
    # Bound padded context memory for long replanning episodes on one device.
    # Cache keys and values are stored per layer in addition to the model weights.
    free_bytes = torch.cuda.get_device_properties(0).total_memory - model.get_memory_footprint()
    cache_per_token = (
        2 * model.config.num_hidden_layers * model.config.num_key_value_heads * model.config.head_dim * 2
    )
    padding_budget = min(24576, max(1, free_bytes // (7 * cache_per_token)))
    entropies = []

    def record_entropy(input_ids, scores):
        # No temperature scaling, truncation or repetition penalties on scouts.
        # Retain a scalar per action token, never a sequence of vocabulary logits.
        logp = scores.float().log_softmax(-1)
        entropies.append(-(logp.exp() * logp).sum(-1))
        return scores

    with torch.inference_mode(), (directory / "traces.jsonl").open("w") as log:
        for start in range(0, len(tasks), size):
            traces = [Trace(t, [], []) for t in tasks[start : start + size]]
            envs = [Environment(t.task) for t in traces]
            contexts = [list(prompt_ids(tokenizer, env)) for env in envs]
            while live := [i for i, env in enumerate(envs) if not env.done]:
                # The padded KV cache grows with the longest active dialogue. Defer
                # part of a batch rather than truncating a decision or an event.
                width = max(len(contexts[i]) for i in live) + cfg["action_tokens"]
                live = live[: max(1, padding_budget // width)]
                inputs = tokenizer.pad(
                    {"input_ids": [contexts[i] for i in live]}, padding=True, return_tensors="pt"
                ).to(model.device)
                # Qwen's generation_config.json enables sampling. Transformers otherwise
                # treats False as a default and silently overrides our greedy setting.
                entropies.clear()
                output = model.generate(
                    **inputs,
                    generation_config=options,
                    use_model_defaults=False,
                    logits_processor=[record_entropy] if scout else None,
                )
                entropy = torch.stack(entropies, dim=1).tolist() if scout else None
                actions = output[:, inputs.input_ids.shape[1] :].tolist()
                for row, (i, ids) in enumerate(zip(live, actions, strict=True)):
                    end = next((j for j, token in enumerate(ids) if token in stop_ids), len(ids))
                    tokens = ids[: end + 1]
                    generated += len(tokens)
                    if scout:
                        traces[i].entropy.extend(entropy[row][: len(tokens)])
                    raw = action_text(tokenizer, tokens)
                    obs = envs[i].step(raw)
                    traces[i].actions.append(raw)
                    traces[i].observations.append(obs)
                    if not envs[i].done:
                        contexts[i].extend(tokens)
                        contexts[i].extend(
                            observation_ids(tokenizer, obs, tokens[-1] == tokenizer.eos_token_id)
                        )
            for trace in traces:
                log.write(encode(asdict(trace)) + "\n")
            log.flush()
    return {"generated": generated}
