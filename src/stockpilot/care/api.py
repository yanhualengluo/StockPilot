import os
from typing import Annotated, Literal

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from psycopg.errors import UniqueViolation
from pydantic import Field

from .. import identity
from . import advice, cases, history, logistics
from .analysis import Plan, analyze
from .catalog import Body, Intake, Key, Qty, day, demo, ingest
from .retrieval import model_name
from .storage import connect


class Open(Body):
    ref: Key
    issue: Literal["missing", "wrong"]
    problem: str = Field(min_length=1, max_length=350)


class Revision(Body):
    revision: int = Field(ge=1, strict=True)


class Confirm(Revision):
    code: Key
    claimed: Qty


class Decision(Revision):
    approve: bool = Field(strict=True)


class Ship(Revision):
    tracking: Key


class Question(Body):
    question: str = Field(min_length=1, max_length=200)
    previous: Plan | None = None


def analyst(request: Request):
    if identity.enabled() and "analyst" not in request.state.roles:
        raise HTTPException(403, "仅客服或分析员可以提交工单和查询统计")
    return request.state.actor or "本机客服"


def routes(reviewer):
    router = APIRouter(prefix="/care", tags=["售后与质量"])

    @router.get("/inference")
    def inference():
        name = model_name()
        if not name:
            return {"model": None, "available": False}
        try:
            resp = httpx.get(
                os.environ["LLM_URL"].rstrip("/") + "/models",
                timeout=3,
                trust_env=False,
                headers={"Authorization": "Bearer " + os.getenv("LLM_API_KEY", "local")},
            ).raise_for_status()
            ready = any(item["id"] == name for item in resp.json()["data"])
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            ready = False
        return {"model": name, "available": ready}

    @router.get("/history")
    def history_overview(actor: str = Depends(analyst)):
        with connect() as c:
            c.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            return history.summary(c)

    @router.get("/history/{category}")
    def history_list(category: Key, actor: str = Depends(analyst)):
        with connect() as c:
            return history.examples(c, category)

    @router.post("/logistics")
    def logistics_event(
        req: Request,
        body: logistics.ParcelDelivered | logistics.ReplacementUpdate,
        actor: str = Depends(reviewer),
    ):
        if identity.enabled() and "supervisor" not in req.state.roles:
            raise HTTPException(403, "仅主管可同步物流事件")
        with connect() as c:
            return logistics.record(c, body, actor)

    @router.get("/workspace")
    def workspace(
        req: Request,
        search: Annotated[str, Query(max_length=100)] = "",
        state: Annotated[list[str] | None, Query()] = None,
    ):
        with connect() as c:
            orders = c.execute("SELECT * FROM care.delivery ORDER BY ref LIMIT 201").fetchall()
            tickets = c.execute(
                """SELECT t.id,t.ref,t.issue,t.status,t.problem,t.updated,t.code
                      FROM care.cases t JOIN care.lines l ON l.ref=t.ref
                      WHERE (%(states)s::text[] IS NULL OR status=ANY(%(states)s))
                        AND strpos(lower(concat_ws(' ',t.id,t.ref,l.order_no,t.code,t.problem)),lower(%(q)s))>0
                      ORDER BY updated DESC,id LIMIT 201""",
                {"states": state, "q": search.strip()},
            ).fetchall()
            counts = c.execute("SELECT status,count(*) AS n FROM care.cases GROUP BY 1").fetchall()
            return {
                "orders": orders[:200],
                "more_orders": len(orders) > 200,
                "tickets": tickets[:200],
                "more_tickets": len(tickets) > 200,
                "counts": {r["status"]: r["n"] for r in counts},
                "today": day(),
                "demo": demo(),
                "model": model_name(),
                "roles": sorted(req.state.roles),
                "review": bool(os.getenv("REVIEW_KEY")) or identity.enabled(),
            }

    @router.post("/intake")
    def intake(req: Request, body: Intake, actor: str = Depends(reviewer)):
        if identity.enabled() and "supervisor" not in req.state.roles:
            raise HTTPException(403, "仅主管可导入数据")
        try:
            with connect() as c:
                return ingest(c, body)
        except UniqueViolation:
            cases.conflict("订单、商品版本或初始库存已存在，未重复导入")

    @router.get("/lines/{ref}")
    def order(ref: Key):
        with connect() as c:
            return cases.order(c, ref)

    @router.post("/lines/{ref}/parcels/{box}/receive")
    def sign(ref: Key, box: Key, actor: str = Depends(reviewer)):
        with connect() as c:
            return cases.signed(c, ref, box)

    @router.post("/cases")
    def create(
        body: Open, idempotency_key: Annotated[Key | None, Header()] = None, actor: str = Depends(analyst)
    ):
        return cases.open_case(**body.model_dump(), actor=actor, key=idempotency_key)

    @router.get("/cases/{key}")
    def detail(key: Key):
        with connect() as c:
            return cases.detail(c, key)

    @router.post("/cases/{key}/advice")
    def suggest(
        key: Key,
        body: Confirm,
        strategy: Literal["rules", "grpo"] = advice.DEFAULT_STRATEGY,
        actor: str = Depends(analyst),
    ):
        with connect() as c:
            c.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            return advice.preview(c, key, strategy=strategy, **body.model_dump())

    @router.post("/cases/{key}/confirm")
    def confirm(key: Key, body: Confirm, actor: str = Depends(analyst)):
        with connect() as c:
            return cases.change(c, key, actor=actor, action="confirm", **body.model_dump())

    @router.post("/cases/{key}/close")
    def close(key: Key, body: Revision, actor: str = Depends(analyst)):
        with connect() as c:
            return cases.change(c, key, body.revision, actor, "close")

    @router.post("/cases/{key}/decision")
    def decide(key: Key, body: Decision, actor: str = Depends(reviewer)):
        with connect() as c:
            return cases.change(c, key, body.revision, actor, "approve" if body.approve else "reject")

    @router.post("/cases/{key}/ship")
    def ship(key: Key, body: Ship, actor: str = Depends(reviewer)):
        with connect() as c:
            return cases.change(c, key, body.revision, actor, "ship", tracking=body.tracking)

    @router.post("/cases/{key}/receive")
    def receive(key: Key, body: Revision, actor: str = Depends(reviewer)):
        with connect() as c:
            return cases.change(c, key, body.revision, actor, "receive")

    @router.post("/analysis")
    def query(body: Question, actor: str = Depends(analyst)):
        return analyze(body.question, body.previous)

    return router
