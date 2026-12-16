"""Bounded read-only probes for the authenticated operator view."""

import asyncio
import logging
import os
from time import perf_counter

import httpx

from . import db, search, tools

log = logging.getLogger(__name__)


def postgres():
    with db.connect() as c:
        version = c.execute("SHOW server_version").fetchone()["server_version"].split()[0]
        return f"PostgreSQL {version}"


def redis():
    if not db.cache().ping():
        raise RuntimeError("Redis ping")
    return "Redis · PONG"


def milvus():
    client = search.client()
    version = client.get_server_version(timeout=4)
    client.list_collections(timeout=4)
    return "Milvus Standalone " + version


async def mcp():
    names = await tools.advertised_tools()
    if not set(tools.registry).issubset(names):
        raise RuntimeError("missing tools")
    return ("Streamable HTTP" if tools.transport() == "streamable-http" else "进程内") + " · 4 个工具"


async def check():
    async def probe(key, fn):
        start = perf_counter()
        try:
            detail = await asyncio.wait_for(fn(), timeout=6)
            status = "ok"
        except Exception as exc:  # noqa: BLE001 - one failed dependency must not hide the others
            log.warning("探测 %s 失败 %s", key, type(exc).__name__)
            detail = "连接或校验失败"
            status = "error"
        return {"name": key, "status": status, "detail": detail, "ms": round((perf_counter() - start) * 1000)}

    async with httpx.AsyncClient(timeout=4, trust_env=False) as client:

        async def fetch(endpoint, path, **kwargs):
            return (
                (await client.get(os.environ[endpoint].rstrip("/") + path, **kwargs))
                .raise_for_status()
                .json()
            )

        async def model():
            response = await fetch(
                "LLM_URL", "/models", headers={"Authorization": "Bearer " + os.getenv("LLM_API_KEY", "local")}
            )
            names = [v["id"] for v in response["data"]]
            selected = os.getenv("LLM_MODEL", "stockpilot")
            if selected not in names:
                raise RuntimeError("model unavailable")
            return selected + " · " + str(len(names)) + " 个模型"

        async def langfuse():
            await fetch(
                "LANGFUSE_BASE_URL",
                "/api/public/traces?limit=1",
                auth=(os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"]),
            )
            return "项目追踪可读"

        async def elastic():
            r = await fetch("ES_URL", "/stockpilot-events-*/_count")
            return f"{r['count']} 条事件"

        async def logstash():
            r = await fetch("LOGSTASH_URL", "/_node/stats/pipelines")
            if not r.get("pipelines"):
                raise RuntimeError("no pipeline")
            return str(sum(x["events"]["out"] for x in r["pipelines"].values())) + " 条已输出"

        async def kibana():
            r = await fetch("KIBANA_URL", "/api/status")
            if r["status"]["overall"]["level"] != "available":
                raise RuntimeError("Kibana not ready")
            return "Kibana " + r["version"]["number"]

        checks = [
            ("业务库存", lambda: asyncio.to_thread(postgres)),
            ("缓存与通知", lambda: asyncio.to_thread(redis)),
            ("FastMCP", mcp),
        ]
        if search.backend() == "milvus-server":
            checks.append(("向量检索", lambda: asyncio.to_thread(milvus)))
        for name, env, fn in [
            ("推理服务", "LLM_URL", model),
            ("Langfuse", "LANGFUSE_BASE_URL", langfuse),
            ("Elasticsearch", "ES_URL", elastic),
            ("Logstash", "LOGSTASH_URL", logstash),
            ("可视化", "KIBANA_URL", kibana),
        ]:
            if os.getenv(env):
                checks.append((name, fn))
        return await asyncio.gather(*(probe(key, fn) for key, fn in checks))
