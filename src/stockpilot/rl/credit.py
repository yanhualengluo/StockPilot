"""Paired counterfactual continuations under a fixed policy and exogenous event tape."""

import hashlib
import math
from statistics import fmean

from .environment import Environment, encode, parse
from .rewards import PASS, misjudged, progress, verify
from .routing import K, p90


def decision_feedback(records, scores, judgments):
    """Binary GRPO plus feedback from the live revision's plan validator.

    The policy still samples the whole trajectory. Only plans can receive an
    additional signal. A failed continuation does not by itself condemn a plan.
    """
    if len(records) == 0 or len(records) % K or not len(records) == len(scores) == len(judgments):
        raise ValueError("Incomplete decision groups")
    if any(r["trace"].task.split != "train" for r in records):
        raise ValueError("Only training outcomes may provide credit")
    outcomes = [float(s >= PASS) for s in scores]
    local = [[] for _ in records]
    for start in range(0, len(records), K):
        group = records[start : start + K]
        if any(r["trace"].task != group[0]["trace"].task for r in group):
            raise ValueError("Decision groups must contain one task")
        # No ranking signal: avoid training on noise or rewarding failed drafts.
        if len(set(outcomes[start : start + K])) < 2:
            continue
        for i, record in enumerate(group, start):
            trace = record["trace"]
            accepted = None
            for step, obs in zip(record["steps"], trace.observations, strict=True):
                if "event" in obs:
                    local[i].clear()
                    accepted = None
                    continue
                if parse(step["raw"]).get("tool") != "plan":
                    continue
                if "error" in obs:
                    local[i].append((*step["span"], -1.0))
                elif obs.get("plan_accepted"):
                    accepted = step["span"]
            # A later approval may have replaced an earlier draft before execution.
            if accepted is not None:
                violations = judgments[i].violations
                if judgments[i].success:
                    local[i].append((*accepted, 1.0))
                elif "efficiency" in violations and "constraints" not in violations:
                    local[i].append((*accepted, -1.0))
    return outcomes, local


def seed_for(*parts):
    return int.from_bytes(hashlib.blake2s(encode(parts).encode(), digest_size=4).digest(), "big")


def decision_nodes(steps, entropy, options):
    ranked = []
    for index, step in enumerate(steps):
        start, end = step["span"]
        uncertainty = p90(entropy[start:end])
        tool = parse(step["raw"]).get("tool")
        critical = tool in ("query", "policy", "plan", "transfer", "replan") or step["state"].stale
        if (options["critical_only"] and not critical) or uncertainty < options["min_entropy"]:
            continue
        ranked.append((uncertainty, index))
    return [i for _, i in sorted(ranked, reverse=True)[: options["nodes"]]]


def process_credit(task, steps):
    env = Environment(task)
    result = []
    for step in steps:
        before = progress(env)
        observation = env.step(step["raw"])
        delta = progress(env) - before
        if "error" in observation:
            delta -= 1 / env.contract.turns
        if env.done:
            delta += float(verify(env).success) - progress(env)
        result.append((*step["span"], delta))
    return result


def identity(raw):
    action = parse(raw)
    if action.get("tool") == "plan":
        rows = action.get("allocations")
        if type(rows) is not dict or any(type(q) is not int for q in rows.values()):
            return None
        action = {**action, "allocations": encode(rows)}
    if not action or any(type(value) not in (int, str) for value in action.values()):
        return None
    return encode(action)


async def branch(task, step, prefix, sample, append_observation, rule, options, seed, *, governed=True):
    """Estimate Q using complete returns. Inputs and states are copied for every branch.

    The episode has one terminal reward including all call costs, hence its undiscounted
    return is exactly that reward. Common random numbers pair the suffixes across actions.
    """
    candidates = [(step["raw"], step["tokens"])]
    seen = {identity(step["raw"])}
    for attempt in range(options["attempts"]):
        raw, tokens = await sample(prefix, seed_for(seed, "alternative", attempt))
        key = identity(raw)
        if key is None or key in seen:
            continue
        seen.add(key)
        candidates.append((raw, tokens))
        if len(candidates) > options["alternatives"]:
            break
    if len(candidates) == 1:
        return None

    estimates = []
    for raw, tokens in candidates:
        returns = []
        for repeat in range(options["repeats"]):
            env = Environment(task)
            env.restore(step["state"])
            context = list(prefix)
            text, action_ids = raw, tokens
            while True:
                observation = env.step(text)
                if env.done:
                    case = verify(env)
                    score = rule.score(case)
                    if not 0 <= score <= 1 or (governed and misjudged(rule, case)):
                        # Reject the entire paired estimate. Keeping only one side would bias Q.
                        return None
                    returns.append(score)
                    break
                context.extend(action_ids)
                context.extend(append_observation(observation, action_ids))
                text, action_ids = await sample(context, seed_for(seed, "suffix", repeat, env.state.turn))
        estimates.append(fmean(returns))
    return estimates[0] - fmean(estimates[1:])


def token_credit(rows, mask, coefficient):
    """Normalize over decisions, not over tokens. RMS keeps zero effects and signs intact."""
    import torch

    values = [value for row in rows for _, _, value in row]
    if not all(map(math.isfinite, values)):
        raise ValueError("Nonfinite credit")
    scale = max(math.sqrt(fmean(x * x for x in values)), 1e-6) if values else 1.0
    result = torch.zeros_like(mask, dtype=torch.float32)
    for i, row in enumerate(rows):
        for start, end, value in row:
            if not 0 <= start < end <= mask.size(1) or not mask[i, start:end].all():
                raise ValueError("Step credit overlaps observations or padding")
            result[i, start:end] = coefficient * value / scale
    return result
