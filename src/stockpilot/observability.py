"""Local structured events plus opt-in, batched Langfuse public ingestion."""

import asyncio
import functools
import inspect
import json
import logging
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx

progress = ContextVar("sp_progress", default=None)
active = ContextVar("sp_trace", default=None)
parent = ContextVar("sp_parent", default=None)
log = logging.getLogger(__name__)


def now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def event(name, **fields):
    dest = os.getenv("STOCKPILOT_LOG")
    if not dest:
        return
    span = active.get()
    row = dict(
        service="stockpilot",
        event_id=uuid4().hex,
        when=now(),
        kind=name,
        tenant=os.getenv("TENANT_ID", "demo"),
        trace_id=span["id"] if span else None,
        **fields,
    )
    try:
        with Path(dest).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    except OSError:
        log.exception("写入本地追踪失败")


def _push(typ, body):
    if entry := active.get():
        entry["batch"].append({"id": uuid4().hex, "timestamp": now(), "type": typ, "body": body})


def send(batch):
    if not os.environ.get("LANGFUSE_PUBLIC_KEY") or not os.getenv("LANGFUSE_BASE_URL"):
        return
    try:
        resp = httpx.post(
            os.environ["LANGFUSE_BASE_URL"].rstrip("/") + "/api/public/ingestion",
            json={"batch": batch},
            auth=(os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"]),
            timeout=6,
            trust_env=False,
        )
        resp.raise_for_status()
        if resp.json().get("errors"):
            log.error("Langfuse 拒收 %s 条事件", len(resp.json()["errors"]))
    except Exception:
        log.exception("Langfuse 发送失败，保留本地日志")


def generation(model, usage):
    if span := active.get():
        span["usage"][parent.get()] = {
            "model": model,
            "usage": {
                "input": usage.get("prompt_tokens", 0),
                "output": usage.get("completion_tokens", 0),
                "total": usage.get("total_tokens", 0),
                "unit": "TOKENS",
            },
        }


@contextmanager
def span(name, kind, args):
    started = now()
    start = time.perf_counter()
    previous = parent.get()
    sid = uuid4().hex[:16]
    tok = parent.set(sid)
    trace = active.get()
    details = {}
    callback = progress.get() if kind == "span" and name != "approval" else None
    step = str(args[0]) if name == "tool" and args else name
    if callback:
        callback(("progress", {"id": sid, "step": step, "state": "running"}))
    if name == "tool" and args:
        details["tool"] = str(args[0])
        details["transport"] = "streamable-http" if os.getenv("MCP_URL") else "memory"
    try:
        yield details
    except BaseException as exc:
        if exc.__class__.__name__ == "GraphInterrupt":
            details["suspended"] = True
        else:
            details["error"] = type(exc).__name__
        raise
    finally:
        elapsed = round((time.perf_counter() - start) * 1000, 2)
        if callback:
            callback(
                (
                    "progress",
                    {
                        "id": sid,
                        "step": step,
                        "state": "failed" if "error" in details else "done",
                        "ms": elapsed,
                    },
                )
            )
        extra = trace["usage"].get(sid, {}) if trace else {}
        event(kind, operation=name, elapsed_ms=elapsed, **details, **extra)
        if trace:
            body = {
                "id": sid,
                "traceId": trace["id"],
                "name": details.get("tool", name),
                "startTime": started,
                "endTime": now(),
                "level": "ERROR" if "error" in details else "DEFAULT",
                "output": details,
                **extra,
            }
            if previous:
                body["parentObservationId"] = previous
            _push("generation-create" if kind == "generation" else "span-create", body)
        parent.reset(tok)


def summarize(meta, v):
    if not isinstance(v, dict):
        return
    for key in ("status", "mode", "source", "origin", "route", "backend"):
        if isinstance(v.get(key), str):
            meta[key] = v[key]
    if "hits" in v:
        meta["documents"] = [r["id"] for r in v["hits"]]
    if "stock" in v:
        meta["warehouses"] = len(v["stock"])
    if "rows" in v:
        meta["rows"] = len(v["rows"])
    if "plan" in v and isinstance(v["plan"], dict):
        meta["route"] = v["plan"].get("route")


def traced(name, kind="span"):
    def wrap(fn):
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_call(*args, **kwargs):
                if kind == "chain":
                    trace = {"id": uuid4().hex, "batch": [], "usage": {}}
                    token = active.set(trace)
                    _push(
                        "trace-create",
                        {
                            "id": trace["id"],
                            "timestamp": now(),
                            "name": name,
                            "sessionId": kwargs.get("session") or kwargs.get("job") or trace["id"],
                            "tags": ["stockpilot", os.getenv("TENANT_ID", "demo")],
                        },
                    )
                try:
                    with span(name, kind, args) as info:
                        value = await fn(*args, **kwargs)
                        summarize(info, value)
                        if kind == "chain":
                            info["task_id"] = value.get("id")
                        return value
                finally:
                    if kind == "chain":
                        active.reset(token)
                        if os.getenv("LANGFUSE_PUBLIC_KEY"):
                            await asyncio.to_thread(send, trace["batch"])

            return async_call

        @functools.wraps(fn)
        def call(*args, **kwargs):
            with span(name, kind, args) as info:
                value = fn(*args, **kwargs)
                summarize(info, value)
                return value

        return call

    return wrap
