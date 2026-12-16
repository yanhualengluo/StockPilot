"""A loopback-only FastMCP worker sharing the web application's read-only tools."""

import asyncio
import hmac
import os
import secrets
import socket
import sys
from contextlib import asynccontextmanager

import httpx
import uvicorn
from starlette.responses import JSONResponse

from . import db, search
from .identity import tenant
from .tools import server


def service():
    expected = "Bearer " + os.environ["MCP_TOKEN"]
    app = server.streamable_http_app()

    async def handler(scope, receive, send):
        if scope["type"] == "http":
            headers = dict(scope["headers"])
            if not hmac.compare_digest(headers.get(b"authorization", b""), expected.encode()):
                return await JSONResponse({"error": "Unauthorized"}, status_code=401)(scope, receive, send)
            if headers.get(b"x-organization") != tenant().encode():
                return await JSONResponse({"error": "Tenant mismatch"}, status_code=403)(scope, receive, send)
            if scope["path"] == "/ready":
                return await JSONResponse({"backend": search.backend()})(scope, receive, send)
        await app(scope, receive, send)

    return handler


@asynccontextmanager
async def sidecar():
    """Pass a bound socket and a per-process token to avoid port and key reuse."""
    if os.getenv("MCP_SIDECAR") != "1":
        yield
        return
    if os.getenv("MCP_URL"):
        raise RuntimeError("请只启用一个 MCP 服务地址或本地托管进程")
    token = secrets.token_urlsafe(32)
    previous = os.environ.get("MCP_TOKEN")
    whitelist = (
        "PATH",
        "HOME",
        "PYTHONPATH",
        "LD_LIBRARY_PATH",
        "LANG",
        "TZ",
        "TMPDIR",
        "CUDA_VISIBLE_DEVICES",
        "ML_DEVICE",
        "ML_THREADS",
        "ML_PYTHON",
        "MODEL_HOME",
        "RETRIEVAL",
        "MILVUS_URI",
        "MILVUS_TOKEN",
        "LLM_URL",
        "LLM_MODEL",
        "LLM_API_KEY",
        "BUSINESS_DATE",
        "STOCKPILOT_HOME",
        "STOCKPILOT_LOG",
    )
    env = {k: os.environ[k] for k in whitelist if k in os.environ}
    env.update(MCP_TOKEN=token, TENANT_ID=tenant(), DATABASE_URL=db.dsn())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "stockpilot.mcp_service",
            str(sock.fileno()),
            pass_fds=(sock.fileno(),),
            env=env,
        )
    try:
        headers = {"Authorization": "Bearer " + token, "X-Organization": tenant()}
        async with httpx.AsyncClient(timeout=1, trust_env=False) as h:
            for _ in range(150):
                if process.returncode is not None:
                    raise RuntimeError("MCP 服务启动失败")
                try:
                    resp = await h.get(url + "/ready", headers=headers)
                    resp.raise_for_status()
                    break
                except httpx.TransportError:
                    await asyncio.sleep(0.1)
            else:
                raise TimeoutError("本地 MCP 服务未就绪")
        os.environ.update(MCP_URL=url + "/mcp", MCP_TOKEN=token)
        yield
    finally:
        os.environ.pop("MCP_URL", None)
        if previous is None:
            os.environ.pop("MCP_TOKEN", None)
        else:
            os.environ["MCP_TOKEN"] = previous
        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 12)
            except TimeoutError:
                process.kill()
                await process.wait()


if __name__ == "__main__":
    with db.connect() as conn:
        if conn.execute("SELECT tenant FROM sp.instance").fetchone()["tenant"] != tenant():
            raise RuntimeError("MCP 连接的库存组织不匹配")
    uvicorn.run(service(), fd=int(sys.argv[1]), access_log=False, log_level="warning")
