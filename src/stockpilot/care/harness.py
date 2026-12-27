"""Shared execution limits and evidence tracking for read-only care decisions."""

import json
import time
from contextlib import contextmanager

import httpx

from .. import llm
from ..observability import active, span
from .retrieval import model_name

MODEL_ERRORS = (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError, AttributeError)
MODEL_SECONDS = 18
CALL_SECONDS = 6


def run_id():
    return (active.get() or {}).get("id")


def infer(messages, usage, *, started, limit, choices=None):
    remaining = MODEL_SECONDS - (time.time() - started)
    if remaining <= 0 or usage["calls"] >= limit:
        usage["fallback"] = "budget"
        raise ValueError("推理预算已用完")
    usage["calls"] += 1
    try:
        result = llm.complete(
            messages,
            model=model_name(),
            choices=choices,
            usage=usage,
            max_tokens=20 if choices else 48,
            timeout=min(remaining, CALL_SECONDS),
        )
    except MODEL_ERRORS as exc:
        usage["fallback"] = "timeout" if isinstance(exc, httpx.TimeoutException) else "provider"
        raise
    if choices and result not in choices:
        usage["fallback"] = "invalid"
        raise ValueError("模型选择了未授权的操作")
    return result


def choose(options, prompt, payload, *, mode, usage, started, limit, default):
    if len(options) == 1:
        return options[0], mode, "constraint"
    if mode == "model":
        try:
            action = infer(
                [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                usage,
                started=started,
                limit=limit,
                choices=options,
            )
            return action, mode, "model"
        except MODEL_ERRORS:
            pass
        # Do not keep calling a failed provider during the same run.
        mode = "fallback"
    action = default()
    if action not in options:
        raise ValueError("无法选择有效操作")
    return action, mode, "rules"


@contextmanager
def read(action, *, allowed, steps, limit, scope=(), source="constraint"):
    if (
        action not in allowed
        or len(steps) >= limit
        or any(s["tool"] == action and tuple(s.get("scope", ())) == tuple(scope) for s in steps)
    ):
        raise ValueError("本次核查不允许执行该工具")
    with span("care_read", "span", ()) as meta:
        meta.update(tool=action, source=source, step=len(steps) + 1, depth=len(scope))
        yield meta
