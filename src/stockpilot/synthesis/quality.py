"""Independent replay, state-delta audit, step attribution and split-aware filtering."""

import re
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from statistics import fmean

from jsonschema import Draft202012Validator

from ..rl.environment import Environment, Task, encode, parse
from ..rl.rewards import allocation, cost, verify
from .graph import family, goal, signature
from .world import public_tools


@lru_cache(maxsize=256)
def validator(schema):
    import json

    return Draft202012Validator(json.loads(schema))


def step_review(env, raw, observation, repeated):
    action = parse(raw)
    name = action.pop("tool", "")
    schemas = {r["function"]["name"]: r["function"]["parameters"] for r in public_tools(env)}
    known = name in schemas
    valid = known and validator(encode(schemas[name])).is_valid(action)
    error = observation.get("error")
    issue = None
    if not known:
        issue = "wrong_tool"
    elif not valid or error in ("arguments", "constraint"):
        issue = "arguments"
    elif error == "missing_information":
        issue = "omission"
    elif error == "stale_revision":
        issue = "stale"
    elif error == "inventory_calculation_mismatch":
        issue = "evidence"
    elif (error and error != "timeout") or observation.get("valid") is False:
        issue = "planning"
    elif repeated:
        issue = "loop"
    elif name == "finish" and not verify(env).success:
        issue = "evidence" if not verify(env).terms["evidence"] else "planning"
    elif name == "transfer" and error is None and not env.state.stale and env.task.version >= 3:
        # Detect a dominated partial plan, while preserving cost ties.
        plan = dict(env.state.plan)
        left = env.destination.shortage - sum(plan.values())
        for w in sorted(set(env.state.stocks) - set(plan), key=lambda w: cost(env, {w: 1})):
            q = min(left, env.capacity(w))
            if q:
                plan[w] = q
                left -= q
        if left or cost(env, plan) * env.contract.min_efficiency > cost(env, allocation(env)):
            issue = "planning"
    return {
        "tool": name,
        "known": known,
        "schema": valid,
        "issue": issue,
        "error": error,
        "dependency": error
        not in (
            "stale_revision",
            "workflow",
            "missing_information",
            "plan_required",
            "transfer_plan_mismatch",
            "draft_incomplete",
            "report_plan_mismatch",
        ),
        "observation_verified": True,
        "redundant": repeated,
        "score": 0.0 if issue else 0.6 if name in ("routes", "drafts", "catalog") else 1.0,
    }


def with_plan_defaults(row):
    """Earlier releases omit inactive planning fields. Preserve all explicit values."""
    return {
        **row,
        "task": {"plan_first": False, "prompt": "basic", **row["task"]},
        "initial": {"proposal": None, **row["initial"]},
    }


def check(row, trace):
    row = with_plan_defaults(row)
    env = Environment(trace.task)
    expected = {
        "task": asdict(trace.task),
        "id": trace.task.key,
        "family": family(trace.task),
        "sku": env.sku,
        "initial": asdict(env.state),
        "prompt": env.messages(),
        "tools": public_tools(env),
        "events": [asdict(e) for e in env.events],
    }
    if any(encode(row[k]) != encode(value) for k, value in expected.items()):
        raise ValueError("Task or prompt drift")
    if len(trace.actions) != len(trace.observations):
        raise ValueError("Unpaired actions")
    seen, steps = Counter(), []
    for raw, obs in zip(trace.actions, trace.observations, strict=True):
        key = (env.state.revision, encode(parse(raw)))
        if encode(env.step(raw)) != encode(obs):
            raise ValueError("Observation drift")
        if obs.get("error") != "timeout":
            seen[key] += 1
        steps.append(step_review(env, raw, obs, seen[key] > 1))
    if not env.done:
        raise ValueError("Incomplete trajectory")
    s, judgment = env.state, verify(env)
    # Reconstruct allowed external changes independently of tool implementation.
    inventory = asdict(Environment(trace.task).state)
    for event in env.events:
        if event.turn <= s.turn:
            if event.kind == "stock":
                inventory["stocks"][event.wh]["on_hand"] -= event.value
            elif event.kind == "delay":
                inventory["stocks"][event.wh]["days"] = event.value
            elif event.kind == "policy":
                inventory["limit"] = event.value
    actual = asdict(s)
    consistent = all(inventory[k] == actual[k] for k in ("stocks", "limit", "buffer"))
    consistent &= s.revision == sum(e.kind != "timeout" and e.turn <= s.turn for e in env.events)
    match = encode(goal(env)) == encode(row["goal"])
    reasons = list(judgment.violations)
    if not trace.task.spec and any(next(iter(parse(raw)), None) != "tool" for raw in trace.actions):
        reasons.append("tool_must_be_first")
    if not match:
        reasons.append("intent")
    if not consistent:
        reasons.append("side_effect")
    if s.errors:
        reasons.extend(s.errors)
    for step in steps:
        if not step["schema"] or not step["dependency"]:
            reasons.append("invalid_step")
    efficiency = min(1, row["features"]["length"] / len(steps))
    score = fmean(
        [
            judgment.terms["completion"],
            float(match),
            float(consistent),
            float(judgment.success),
            efficiency,
            fmean(x["score"] for x in steps),
        ]
    )
    return {
        "hard_pass": not reasons,
        "success": judgment.success and consistent and match,
        "rules": judgment.terms,
        "consistent": consistent,
        "intent": match,
        "efficiency": efficiency,
        "steps": steps,
        "score": score,
        "reasons": sorted(set(reasons)),
    }


def critical_steps(review):
    steps = review["steps"]
    priority = {
        "wrong_tool": 4,
        "arguments": 4,
        "planning": 3,
        "stale": 5,
        "omission": 5,
        "loop": 2,
        "evidence": 3,
    }
    ranked = []
    for i, step in enumerate(steps):
        issue = step["issue"]
        if not issue and (i == len(steps) - 1 or step["tool"] in ("transfer", "replan")):
            issue = "planning"
        if i and steps[i - 1]["error"] == "timeout" and issue:
            issue = "recovery"
        if issue:
            ranked.append((priority.get(issue, 5), -i, issue))
    return [(-neg, issue) for _, neg, issue in sorted(ranked, reverse=True)]


def document(row):
    # Compare user intent plus business context. No reference actions, run IDs or generator seeds.
    state = row["initial"]
    return row["prompt"][1]["content"] + encode(
        {
            "sku": row["sku"],
            "events": row["events"],
            "inventory": state["stocks"],
            "policy": [state["limit"], state["buffer"]],
        }
    )


def shingles(text):
    tokens = re.findall(r"[a-zA-Z]+|\d+|[\u4e00-\u9fff]", text)
    return {" ".join(tokens[i : i + 4]) for i in range(max(1, len(tokens) - 3))}


class Index:
    """Stream in eval/dev first, then ranked candidates. LSH is only a candidate generator."""

    def __init__(self, lexical, semantic, chain_cap, seed):
        from datasketch import MinHashLSH

        self.lexical, self.semantic, self.cap = lexical, semantic, chain_cap
        self.seed = seed
        self.lsh = MinHashLSH(threshold=lexical, num_perm=128)
        self.docs, self.entries, self.chains = {}, [], Counter()
        self.families, self.skus = {}, {}
        self.interactions = {}
        self.structures = {}
        self.clusters = []

    def add(self, row, vector, trace=None, *, apply=True):
        import numpy as np
        from datasketch import MinHash

        split, family_id, sku = row["task"]["split"], row["family"], row["sku"]
        key = row["id"]
        env = Environment(Task(**row["task"]))
        mode = env.world
        variant = mode.controls.variant if mode else "direct"
        self.interactions[key] = (family_id, variant)

        def comparable(other):
            # Siblings with a different disclosure/fault protocol teach different decisions.
            other_family, other_variant = self.interactions[other]
            return family_id != other_family or variant == other_variant

        for group, item in ((self.families, family_id), (self.skus, sku)):
            if group.setdefault(item, split) != split:
                raise ValueError("Split contamination")
        words = shingles(document(row))
        mh = MinHash(num_perm=128, seed=self.seed)
        mh.update_batch([w.encode() for w in sorted(words)])
        vec = np.asarray(vector, dtype=float)
        if vec.ndim != 1 or not np.isfinite(vec).all() or not np.linalg.norm(vec):
            raise ValueError("Invalid embedding")
        vec = vec / np.linalg.norm(vec)
        cluster = None
        for other in sorted(self.lsh.query(mh)):
            tokens, partition = self.docs[other]
            sim = len(words & tokens) / len(words | tokens)
            if sim >= self.lexical and comparable(other) and (apply or partition != split):
                return {"reason": "contamination" if partition != split else "minhash", "other": other}
        for other, partition, embedding in self.entries:
            similarity = float(vec @ embedding)
            if similarity >= self.semantic and comparable(other) and (apply or partition != split):
                return {"reason": "contamination" if partition != split else "embedding", "other": other}
        for i, center in enumerate(self.clusters):
            if float(vec @ center) >= min(self.semantic, 0.93):
                cluster = i
                break
        if trace:
            chain = ">".join(signature(trace))
            shape = (
                chain,
                sku,
                env.target,
                env.destination.shortage // 10,
                variant,
                tuple(e.kind for e in env.events),
            )
            if apply and shape in self.structures:
                return {"reason": "structure", "chain": chain, "other": self.structures[shape]}
            if apply and self.chains[chain] >= self.cap:
                return {"reason": "structure", "chain": chain}
            self.structures[shape] = key
            self.chains[chain] += 1
        if cluster is None:
            cluster = len(self.clusters)
            self.clusters.append(vec)
        self.docs[key] = (words, split)
        self.lsh.insert(key, mh)
        self.entries.append((key, split, vec))
        return {"cluster": cluster}
