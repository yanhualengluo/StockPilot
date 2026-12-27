import os
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from psycopg.errors import UniqueViolation
from pydantic import Field

from .. import db, identity
from . import cases
from .analysis import Plan, analyze
from .catalog import Body, Intake, Key, Qty, day, demo, ingest
from .retrieval import model_name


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

    @router.get("/workspace")
    def workspace(
        req: Request,
        search: Annotated[str, Query(max_length=100)] = "",
        state: Annotated[list[str] | None, Query()] = None,
    ):
        with db.connect() as c:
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
            with db.connect() as c:
                return ingest(c, body)
        except UniqueViolation:
            cases.conflict("订单、商品版本或初始库存已存在，未重复导入")

    @router.get("/lines/{ref}")
    def order(ref: Key):
        with db.connect() as c:
            return cases.order(c, ref)

    @router.post("/lines/{ref}/parcels/{box}/receive")
    def sign(ref: Key, box: Key, actor: str = Depends(reviewer)):
        with db.connect() as c:
            return cases.signed(c, ref, box)

    @router.post("/cases")
    def create(
        body: Open, idempotency_key: Annotated[Key | None, Header()] = None, actor: str = Depends(analyst)
    ):
        return cases.open_case(**body.model_dump(), actor=actor, key=idempotency_key)

    @router.get("/cases/{key}")
    def detail(key: Key):
        with db.connect() as c:
            return cases.detail(c, key)

    @router.post("/cases/{key}/confirm")
    def confirm(key: Key, body: Confirm, actor: str = Depends(analyst)):
        with db.connect() as c:
            return cases.change(c, key, actor=actor, action="confirm", **body.model_dump())

    @router.post("/cases/{key}/close")
    def close(key: Key, body: Revision, actor: str = Depends(analyst)):
        with db.connect() as c:
            return cases.change(c, key, body.revision, actor, "close")

    @router.post("/cases/{key}/decision")
    def decide(key: Key, body: Decision, actor: str = Depends(reviewer)):
        with db.connect() as c:
            return cases.change(c, key, body.revision, actor, "approve" if body.approve else "reject")

    @router.post("/cases/{key}/ship")
    def ship(key: Key, body: Ship, actor: str = Depends(reviewer)):
        with db.connect() as c:
            return cases.change(c, key, body.revision, actor, "ship", tracking=body.tracking)

    @router.post("/cases/{key}/receive")
    def receive(key: Key, body: Revision, actor: str = Depends(reviewer)):
        with db.connect() as c:
            return cases.change(c, key, body.revision, actor, "receive")

    @router.post("/analysis")
    def query(body: Question, actor: str = Depends(analyst)):
        return analyze(body.question, body.previous)

    return router
