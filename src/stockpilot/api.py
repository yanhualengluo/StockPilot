import asyncio
import hashlib
import hmac
import json
import os
import time
from contextlib import asynccontextmanager, suppress
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from . import db, graph, identity, operations, policy, replenishment, runtime, search, streaming, wms
from .care import api as care
from .care import catalog, consult
from .care.storage import managed_connections
from .mcp_service import sidecar
from .observability import event
from .query import METRICS


def matches(got, env):
    key = os.getenv(env)
    return bool(key) and hmac.compare_digest(got.encode(), key.encode())


def authorized(req: Request, x_api_key: str = Header(default="")):
    req.state.actor = None
    req.state.roles = set()
    if identity.enabled():
        who, roles = identity.principal(
            req.headers.get("authorization", "").removeprefix("Bearer ") or x_api_key
        )
        if not roles.intersection({"analyst", "reviewer", "supervisor", "receiver"}):
            raise HTTPException(403, "没有库存工作台访问权限")
        if (
            req.url.path.endswith(("/ask", "/ask/stream", "/clarify", "/replenishment"))
            and "analyst" not in roles
        ):
            raise HTTPException(403, "仅分析员可提问和申请调拨")
        req.state.actor, req.state.roles = who, roles
    elif os.getenv("API_KEY") and not matches(x_api_key, "API_KEY"):
        raise HTTPException(401, "需要工作台访问密钥")
    if req.method == "POST":
        if req.state.actor:
            scope = json.dumps([identity.tenant(), req.state.actor, req.scope["route"].path])
            bucket = "user:" + hashlib.sha256(scope.encode()).hexdigest()
        else:
            bucket = "ip:" + (req.client.host if req.client else "local")
        if not operations.permitted(bucket):
            raise HTTPException(429, "请求过快，请稍后再试")


def reviewer(req: Request, x_review_key: str = Header(default="")):
    if identity.enabled():
        who, roles = identity.principal(x_review_key) if x_review_key else (req.state.actor, req.state.roles)
        needed = {"receiver"} if req.url.path.endswith("/receive") else {"reviewer", "supervisor"}
        if not roles.intersection(needed):
            raise HTTPException(403, "不具备审批或签收权限")
        req.state.roles = roles
        return who
    if os.getenv("REVIEW_KEY"):
        if not matches(x_review_key, "REVIEW_KEY"):
            raise HTTPException(403, "需要审批密钥")
        return "审批员"
    return "本机演示员"


@asynccontextmanager
async def lifespan(app):
    if os.getenv("API_KEY") and not os.getenv("REVIEW_KEY"):
        raise RuntimeError("配置 API_KEY 时请同时设置 REVIEW_KEY")
    await asyncio.to_thread(db.init)
    await asyncio.to_thread(catalog.init)
    await asyncio.to_thread(operations.rank_shortages)
    async with sidecar():
        with managed_connections():
            tasks = [asyncio.create_task(fn()) for fn in (operations.worker, consult.worker)]
            try:
                yield
            finally:
                for task in tasks:
                    task.cancel()
                for task in tasks:
                    with suppress(asyncio.CancelledError):
                        await task


app = FastAPI(title="StockPilot · 家具售后与库存", lifespan=lifespan)
api = APIRouter(prefix="/api", dependencies=[Depends(authorized)])


@app.middleware("http")
async def access(request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        event(
            "http",
            path=request.url.path,
            status_code=response.status_code,
            method=request.method,
            elapsed_ms=round(1000 * (time.perf_counter() - start)),
        )
    return response


@app.exception_handler(graph.Conflict)
async def conflict(_, exc):
    return JSONResponse({"detail": str(exc)}, 409)


@app.exception_handler(LookupError)
async def missing(_, exc):
    return JSONResponse({"detail": str(exc)}, 404)


@app.exception_handler(ValueError)
async def invalid(_, exc):
    return JSONResponse({"detail": str(exc)[:220]}, 422)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(db.HERE / "static/index.html", headers={"Cache-Control": "no-cache"})


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Ask(Body):
    question: str = Field(min_length=1, max_length=300)
    session: str | None = Field(None, pattern="^[a-zA-Z0-9_-]{1,80}$")


class More(Body):
    text: str = Field(min_length=1, max_length=60)


class Decision(Body):
    revision: int = Field(ge=1, le=3)
    approve: bool = Field(strict=True)


@api.get("/runtime")
async def dependencies():
    return await runtime.check()


@api.get("/workspace")
def workspace():
    with db.connect() as c:
        c.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        backlog = c.execute("SELECT count(*) AS n FROM sp.wms_sync WHERE sent IS NULL").fetchone()["n"]
        stock = c.execute("SELECT * FROM sp.stock ORDER BY shortage DESC,sku,wh").fetchall()
        tasks = c.execute("""SELECT id,question,status,session,updated,result->>'answer' AS answer FROM sp.tasks
                           WHERE status IN ('approval','clarify') OR id IN
                           (SELECT id FROM sp.tasks ORDER BY updated DESC LIMIT 100) ORDER BY updated DESC""").fetchall()
        orders = c.execute("SELECT * FROM sp.transfers ORDER BY created DESC").fetchall()
        notices = c.execute("SELECT * FROM sp.notifications ORDER BY event_id DESC LIMIT 50").fetchall()
    return {
        "stock": stock,
        "tasks": tasks,
        "orders": orders,
        "notices": notices,
        "rank": operations.top(),
        "warehouses": db.WH,
        "metrics": {k: v[0] for k, v in METRICS.items()},
        "books": [policy.clauses(v) for v in policy.EDITIONS],
        "today": policy.today(),
        "config": {
            "wms": wms.enabled(),
            "backlog": backlog,
            "review": bool(os.getenv("REVIEW_KEY")) or identity.enabled(),
            "tenant": identity.tenant(),
            "oidc": identity.enabled(),
            "threshold": int(os.getenv("DUAL_APPROVAL_QTY", "50")),
            "search": search.mode(),
            "vector": search.backend(),
            "model": os.getenv("LLM_MODEL", "stockpilot") if os.getenv("LLM_URL") else None,
        },
    }


class Deadline(Body):
    deadline: int = Field(strict=True, ge=1, le=9999)


class WarehouseEstimate(Deadline):
    sku: str = Field(pattern=r"^SKU-[0-9]{4}$")
    target: str = Field(pattern="^[A-Z]{2}$")
    hours: dict[str, Annotated[int, Field(strict=True, ge=0, le=9999)]] = Field(max_length=200)


class SheetEstimate(Deadline):
    sheet: str = Field(min_length=1, max_length=65536)


@api.post("/replenishment")
def estimate_replenishment(body: WarehouseEstimate | SheetEstimate):
    if isinstance(body, SheetEstimate):
        rows, target, hours = replenishment.parse_sheet(body.sheet)
    else:
        rows, target, hours = db.inventory(body.sku), body.target, body.hours
    return replenishment.estimate(rows, target, hours, body.deadline)


@api.post("/ask")
async def ask(
    req: Request, body: Ask, idempotency_key: str | None = Header(None, pattern="^[A-Za-z0-9_-]{1,96}$")
):
    return await graph.run(
        job=idempotency_key, question=body.question, session=body.session, requester=req.state.actor
    )


@api.post("/ask/stream")
async def ask_stream(
    req: Request, body: Ask, idempotency_key: str | None = Header(None, pattern="^[a-zA-Z0-9_-]{1,96}$")
):
    return streaming.stream(body.question, body.session, req.state.actor, idempotency_key)


@api.get("/tasks/{job}")
def read(job: str):
    return graph.read_task(job)


@api.post("/tasks/{job}/clarify")
async def clarify(req: Request, job: str, body: More):
    return await graph.run(job=job, action=body.model_dump(), requester=req.state.actor)


@api.post("/tasks/{job}/decision")
async def decide(req: Request, job: str, body: Decision, actor: str = Depends(reviewer)):
    return await graph.run(
        job=job, action={**body.model_dump(), "actor": actor, "roles": sorted(req.state.roles)}
    )


@api.post("/transfers/{code}/receive")
def receive(code: str, actor: str = Depends(reviewer)):
    result = operations.receive(code, actor)
    operations.rank_shortages()
    return result


@api.get("/wms/reconciliation")
def reconciliation():
    return wms.reconcile()


@api.post("/wms/import")
def synchronize(req: Request, actor: str = Depends(reviewer)):
    if identity.enabled() and "supervisor" not in req.state.roles:
        raise HTTPException(403, "仅主管可以导入库存")
    result = wms.reconcile(True)
    operations.rank_shortages()
    event("wms", operation="pull", items=result["applied"])
    return result


api.include_router(care.routes(reviewer))
app.include_router(api)
app.mount("/assets", StaticFiles(directory=db.HERE / "static/assets", check_dir=False), name="assets")
