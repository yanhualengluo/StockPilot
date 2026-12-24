"""Optional arithmetic encoding of *model outputs*. Decoder has no environment access."""

import json
import re

from ..rl.dialogue import Response, observation_ids, prompt_ids
from ..rl.environment import Environment, parse

# Bounded arithmetic only. No evaluation of Python, names, indexes, variables or lookups.
SUM = r"[0-9]{1,4}(?:[+-][0-9]{1,4}){0,9}"


def arithmetic(text):
    def compute(s):
        return sum(int(n) for n in re.findall(r"[+-]?[0-9]+", s))

    if re.fullmatch(SUM, text):
        return compute(text)
    if m := re.fullmatch(rf"(min|max)\(({SUM}),({SUM})\)", text):
        return (min if m[1] == "min" else max)(compute(m[2]), compute(m[3]))
    raise ValueError("Unsupported integer expression")


def decode(raw):
    if '"=' not in raw:
        return raw
    action = parse(raw)
    if not action:
        return raw
    try:
        for key, value in action.items():
            if isinstance(value, str) and value.startswith("="):
                action[key] = arithmetic(value[1:])
    except ValueError:
        return raw
    return json.dumps(action, ensure_ascii=False, separators=(",", ":"))


def encode_actions(trace):
    """Training labels only. Infer expressions from evidence visible before that action."""
    env = Environment(trace.task)
    if trace.task.split != "train":
        raise ValueError("No reference generation on held-out samples")
    stocks = policy = None
    draft = {}
    for raw, obs in zip(trace.actions, trace.observations, strict=True):
        item = parse(raw)
        tool = item["tool"]
        if stocks and tool in ("finish", "transfer"):
            h, r, s, a = stocks[env.target][:4]
            gap = f"{s}-{h}+{r}-{a}"
            if tool == "finish":
                item.update(available=f"={h}-{r}", shortage=f"=max(0,{gap})")
            elif policy:
                x = gap + "".join("-" + str(q) for q in draft.values())
                if arithmetic(x) == item["qty"]:
                    item["qty"] = "=" + x
                else:
                    h, r, s = stocks[item["source"]][:3]
                    cap = f"min({policy['limit']},{h}-{r}-{s}-{policy['buffer']})"
                    if arithmetic(cap) == item["qty"]:
                        item["qty"] = "=" + cap
        text = json.dumps(item, ensure_ascii=False, separators=(",", ":"))
        if parse(decode(text)) != parse(raw):
            raise ValueError("Expression altered the action")
        yield text
        if obs.get("event", {}).get("kind") not in (None, "timeout") or tool == "replan":
            stocks = policy = None
            draft = {}
        elif "error" not in obs:
            if tool == "query":
                stocks = obs
            elif tool == "policy":
                policy = obs
            elif tool == "transfer":
                draft = obs["draft"]


def serialize(tokenizer, trace, codec):
    if codec != "expr":
        raise ValueError(codec)
    env = Environment(trace.task)
    trace.replay()
    prompt = list(prompt_ids(tokenizer, env))
    response = Response()
    for raw, obs in zip(encode_actions(trace), trace.observations, strict=True):
        ids = tokenizer.encode(raw, add_special_tokens=False) + [tokenizer.eos_token_id]
        env.step(decode(raw))
        response.append(ids, () if env.done else observation_ids(tokenizer, obs, True))
    return prompt + response.ids, [-100] * len(prompt) + [
        t if m else -100 for t, m in zip(response.ids, response.mask, strict=True)
    ]
