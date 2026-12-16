import os
import re
from functools import wraps
from typing import Annotated, Any

import httpx
from fastapi.encoders import jsonable_encoder
from langchain_core.tools import StructuredTool
from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult
from pydantic import Field

from . import db
from .identity import tenant
from .observability import active, parent, traced
from .query import Plan, query
from .search import retrieve

server = FastMCP("stockpilot", stateless_http=True, json_response=True)
registry = {}


def expose(fn):
    tool = StructuredTool.from_function(fn)
    registry[fn.__name__] = tool

    @wraps(fn)
    async def run(**params):
        # Keep blocking DB and embedding calls off the MCP event loop.
        meta = server.get_context().request_context.meta
        reference = getattr(meta, "stockpilotTrace", None)
        if not reference or not isinstance(reference, dict):
            return await tool.ainvoke(params)
        trace_id, span_id = reference.get("trace"), reference.get("parent")
        if not re.fullmatch("[a-f0-9]{32}", str(trace_id)) or not re.fullmatch("[a-f0-9]{16}", str(span_id)):
            raise ValueError("Invalid trace context")
        remote = {"id": trace_id, "usage": {}, "batch": []}
        a = active.set(remote)
        b = parent.set(span_id)
        try:
            value = await tool.ainvoke(params)
            return CallToolResult(
                content=[], structuredContent=jsonable_encoder(value), _meta={"observations": remote["batch"]}
            )
        finally:
            parent.reset(b)
            active.reset(a)

    server.tool()(run)
    return fn


Text = Annotated[str, Field(min_length=1, max_length=500)]


@expose
def inventory_query(question: Text, plan: Plan) -> dict[str, Any]:
    """按库存指标、仓库和商品执行只读问数，返回受控 SQL 和数据。"""
    return query(question, plan)


@expose
def stock_snapshot(sku: Annotated[str, Field(pattern=r"^SKU-\d{4}$")]) -> dict[str, Any]:
    """读取指定 SKU 在各仓的库存快照、在途量和版本。"""
    return {"stock": db.inventory(sku)}


@expose
def policy_search(question: Text, for_transfer: bool = False) -> dict[str, Any]:
    """按问题日期查询制度条款，调拨审批仅使用当前生效条款。"""
    return retrieve(question, for_transfer)


@expose
def transfer_status(question: Text, wh: str | None = None, sku: str | None = None) -> dict[str, Any]:
    """按单号、仓库或 SKU 查看最近调拨状态。"""
    m = re.search(r"TR-[A-Z0-9]+", question.upper())
    with db.connect() as c:
        rows = c.execute(
            """SELECT id,sku,source,target,qty,status FROM sp.transfers
         WHERE (%(wh)s::text IS NULL OR %(wh)s IN (source,target))
         AND (%(sku)s::text IS NULL OR sku=%(sku)s)
         AND (%(id)s::text IS NULL OR id=%(id)s) ORDER BY created DESC LIMIT 20""",
            {"wh": wh, "sku": sku, "id": m[0] if m else None},
        ).fetchall()
    return {"transfers": rows}


def transport():
    return "streamable-http" if os.getenv("MCP_URL") else "memory"


async def _http_call(name=None, params=None):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    url = os.environ["MCP_URL"]
    headers = {"X-Organization": tenant()}
    if token := os.getenv("MCP_TOKEN"):
        parsed = httpx.URL(url)
        if parsed.host not in {"127.0.0.1", "localhost", "::1"} and parsed.scheme != "https":
            raise ValueError("非本机 MCP 令牌仅允许通过 HTTPS 发送")
        headers["Authorization"] = "Bearer " + token
    trace = active.get()
    managed = os.getenv("MCP_SIDECAR") == "1"
    meta = {"stockpilotTrace": {"trace": trace["id"], "parent": parent.get()}} if managed and trace else None
    async with (
        httpx.AsyncClient(timeout=260, headers=headers, trust_env=False) as h,
        streamable_http_client(url, http_client=h) as (rx, tx, _),
        ClientSession(rx, tx) as client,
    ):
        await client.initialize()
        if not name:
            return sorted(t.name for t in (await client.list_tools()).tools)
        result = await client.call_tool(name, params, meta=meta)
    if managed and trace:
        trace["batch"].extend((result.meta or {}).get("observations", []))
    return result


async def advertised_tools():
    if os.getenv("MCP_URL"):
        return await _http_call()
    return sorted(t.name for t in await server.list_tools())


@traced("tool")
async def invoke(name, **params):
    if name not in registry:
        raise ValueError("未知工具")
    if os.getenv("MCP_URL"):
        result = await _http_call(name, params)
    else:
        from mcp.shared.memory import create_connected_server_and_client_session

        async with create_connected_server_and_client_session(server) as client:
            result = await client.call_tool(name, params)
    if result.isError or result.structuredContent is None:
        raise RuntimeError("MCP 工具执行失败")
    return result.structuredContent


if __name__ == "__main__":
    server.run()
