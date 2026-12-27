import base64
import os
from typing import Annotated, Literal

import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Query, Request
from psycopg.errors import QueryCanceled, UniqueViolation
from pydantic import Field

from .. import identity
from .. import inference as ml_runtime
from . import advice, cases, consult, history, investigation, logistics
from .analysis import Plan, analyze
from .catalog import Body, Intake, Key, Qty, day, demo, ingest
from .retrieval import model_name
from .storage import connect


class Turn(Body):
    turn: int = Field(ge=0, strict=True)
    message: str = Field(min_length=1, max_length=350)
    reset: bool = Field(default=False, strict=True)


class Photo(Body):
    image: str = Field(min_length=12, max_length=2_800_000)


class Reference(Body):
    key: Key
    turn: int = Field(ge=1, strict=True)


class Open(Body):
    consultation: Reference | None = None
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

    @router.post("/photo")
    def photo(body: Photo, actor: str = Depends(analyst)):
        if not os.getenv("CARE_VISION_MODEL"):
            raise HTTPException(503, "未配置本地视觉模型，请手动填写标签信息")
        data = base64.b64decode(body.image, validate=True)
        if not (
            data.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n"))
            or (data.startswith(b"RIFF") and data[8:12] == b"WEBP")
        ):
            raise ValueError("只支持 JPEG、PNG 和 WebP 静态图片")
        try:
            return {"observation": ml_runtime.ml("describe", image=body.image)[:350]}
        except (RuntimeError, OSError, ValueError):
            raise HTTPException(422, "未能识别图片，请检查格式或手动核对标签") from None

    @router.get("/lines/{ref}/consult/{key}")
    def consultation(ref: Key, key: Key, actor: str = Depends(analyst)):
        return consult.read(ref, actor, key)

    @router.post("/lines/{ref}/consult/{key}")
    async def diagnose(ref: Key, key: Key, body: Turn, actor: str = Depends(analyst)):
        return await consult.ask(
            session=consult.thread_id(ref, actor, key), ref=ref, owner=actor, key=key, **body.model_dump()
        )

    @router.get("/followups")
    def followups(actor: str = Depends(analyst)):
        with connect() as c:
            return consult.inbox(c, actor)

    @router.post("/lines/{ref}/consult/{key}/retry")
    def retry(ref: Key, key: Key, background: BackgroundTasks, actor: str = Depends(analyst)):
        result = consult.retry(consult.thread_id(ref, actor, key))
        background.add_task(consult.resume_arrivals, ref)
        return result

    @router.post("/lines/{ref}/consult/{key}/clear")
    def clear(ref: Key, key: Key, actor: str = Depends(analyst)):
        return consult.discard(consult.thread_id(ref, actor, key))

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
        background: BackgroundTasks,
        body: logistics.ParcelDelivered | logistics.ReplacementUpdate,
        actor: str = Depends(reviewer),
    ):
        if identity.enabled() and "supervisor" not in req.state.roles:
            raise HTTPException(403, "仅主管可同步物流事件")
        with connect() as c:
            result = logistics.record(c, body, actor)
        if result["applied"] and isinstance(body, logistics.ParcelDelivered):
            background.add_task(consult.resume_arrivals, body.ref)
        return result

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
                "followups": consult.inbox(c, analyst(req))
                if not identity.enabled() or "analyst" in req.state.roles
                else [],
                "today": day(),
                "demo": demo(),
                "model": model_name(),
                "vision": bool(os.getenv("CARE_VISION_MODEL")),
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
            cases.conflict("订单、手册章节、商品版本或初始库存已存在，未重复导入")

    @router.get("/lines/{ref}")
    def order(ref: Key):
        with connect() as c:
            return cases.order(c, ref)

    @router.post("/lines/{ref}/parcels/{box}/receive")
    def sign(ref: Key, box: Key, background: BackgroundTasks, actor: str = Depends(reviewer)):
        with connect() as c:
            result = cases.signed(c, ref, box)
        background.add_task(consult.resume_arrivals, ref)
        return result

    @router.post("/cases")
    def create(
        body: Open, idempotency_key: Annotated[Key | None, Header()] = None, actor: str = Depends(analyst)
    ):
        fields = body.model_dump(exclude={"consultation"})
        if body.consultation:
            return consult.open_from_chat(
                **fields, actor=actor, request_id=idempotency_key, **body.consultation.model_dump()
            )
        return cases.open_case(**fields, actor=actor, key=idempotency_key)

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

    @router.post("/analysis/investigate")
    async def investigate(body: investigation.Request, actor: str = Depends(analyst)):
        try:
            return await investigation.run(body)
        except QueryCanceled as exc:
            raise HTTPException(503, "调查超时，请缩短时段或选定一个分组") from exc

    return router
