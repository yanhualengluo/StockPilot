import asyncio
import json
import logging
import os
import time
from typing import TypedDict
from uuid import uuid4

import psycopg
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from psycopg.types.json import Jsonb

from . import db, identity, operations
from .agents import PolicyAgent, investigate, negotiate
from .llm import traced
from .observability import active
from .planning import understand
from .query import GROUPS, METRICS, Plan
from .tools import invoke


class State(TypedDict, total=False):
    job: str
    question: str
    previous: dict
    plan: dict
    origin: str
    steps: list
    answer: str
    data: dict
    rules: dict
    proposal: dict
    revision: int
    decision: dict
    order: str
    status: str


def note(s, agent, info):
    return s.get("steps", []) + [{"agent": agent, "detail": info}]


async def route(s):
    question = s["question"]
    plan, origin = await asyncio.to_thread(understand, question, s.get("previous"))
    if plan.route == "transfer":
        for _ in range(3):
            if plan.wh and plan.sku:
                break
            more = interrupt({"status": "clarify", "answer": "请补充目标仓库和商品，例如杭州仓 SKU-1001。"})
            question += " " + more["text"]
            plan, origin = await asyncio.to_thread(understand, question, s.get("previous"))
        if not plan.wh or not plan.sku:
            return {"status": "blocked", "answer": "未取得完整仓库和商品信息，请重新申请。"}
    return {
        "plan": plan.model_dump(),
        "origin": origin,
        "question": question,
        "steps": note(
            s,
            "任务路由",
            {"query": "库存问数", "policy": "制度检索", "transfer": "调拨决策", "status": "调拨单查询"}[
                plan.route
            ],
        ),
    }


async def analyze(s):
    p = Plan(**s["plan"])
    q = s["question"]
    if p.route == "status":
        data = await invoke("transfer_status", question=q, wh=p.wh, sku=p.sku)
        rows = data["transfers"]
        answer = "\n".join(
            f"{r['id']} · {db.WH[r['source']]} → {db.WH[r['target']]} · {r['sku']} × {r['qty']} · "
            + ("已签收" if r["status"] == "received" else "运输中")
            for r in rows
        )
        return {
            "data": data,
            "status": "done",
            "answer": answer or "当前范围没有调拨单。",
            "steps": note(s, "数据分析", "核查调拨台账"),
        }
    data = await invoke("inventory_query", question=q, plan=s["plan"])
    first = next(iter(data["rows"]), {})
    key = METRICS[p.metric][0]
    scope = " ".join(x for x in [p.region, db.WH.get(p.wh), p.category, p.sku] if x) or "全部仓库"
    amount = first.get("value")
    if amount is None:
        answer = "没有符合条件的库存记录。"
    elif p.group == "all":
        answer = f"{scope}的{key}为 {amount:,} 件。"
    else:
        answer = f"{scope}{GROUPS[p.group]}汇总，{first['bucket']}的{key}最高，为 {amount:,} 件。"
    return {
        "data": data,
        "answer": answer,
        "status": "done",
        "steps": note(s, "数据分析", f"口径校验与只读查询 · {data['source']}"),
    }


async def knowledge(s):
    rules, _ = await PolicyAgent().run(s["question"])
    hits = rules["hits"]
    answer = (hits[0]["text"] + f" 〔{hits[0]['id']}〕") if hits else "指定日期没有可用制度，不能据此作答。"
    return {
        "rules": rules,
        "answer": answer,
        "status": "done",
        "steps": note(s, "知识检索", rules["day"] + " · " + rules["mode"]),
    }


async def decide(s):
    p = Plan(**s["plan"])
    rec, discussion = await negotiate(s)
    revision = s.get("revision", 0) + 1
    steps = s["steps"] + discussion + [{"agent": "调拨决策", "detail": rec["reason"]}]
    if not rec.get("qty"):
        return {"status": "blocked", "answer": rec["reason"], "steps": steps, "proposal": {}}
    answer = (
        f"建议从{db.WH[rec['source']]}调拨 {rec['qty']} 件{rec['product']}至{db.WH[p.wh]}。" + rec["reason"]
    )
    if p.requested and p.requested != rec["qty"]:
        answer += f"申请数量为 {p.requested} 件，已按实际缺口、可调量及制度上限调整。"
    if revision > 1:
        answer = "库存或制度已变化，需重新审批。" + answer
    return {"proposal": rec, "revision": revision, "status": "approval", "answer": answer, "steps": steps}


def approval(s):
    decision = interrupt({"status": "approval", "answer": s["answer"]})
    if decision["revision"] != s["revision"]:
        raise ValueError("建议版本已变化")
    return {
        "decision": decision,
        "steps": note(s, "人工审批", decision["actor"] + (" 通过" if decision["approve"] else " 驳回")),
    }


async def commit(s):
    if not s["decision"]["approve"]:
        return {"status": "rejected", "answer": "建议已驳回，未变动库存。"}
    code = await asyncio.to_thread(
        operations.dispatch, s["job"], Plan(**s["plan"]), s["proposal"], s["revision"], s["decision"]["actor"]
    )
    if not code:
        capped = s["revision"] >= 3
        return {
            "status": "blocked" if capped else "replan",
            "answer": "多次发生库存冲突，请重新申请。" if capped else "库存变化，重新核查。",
            "steps": note(s, "版本冲突", "未扣减库存，原审批失效"),
        }
    return {
        "order": code,
        "status": "done",
        "answer": f"{code} 已发货，目的仓等待签收。",
        "steps": note(s, "调拨执行", "已核对双仓版本并提交事务"),
    }


def workflow(saver):
    g = StateGraph(State)
    for fn in [route, analyze, knowledge, investigate, decide, approval, commit]:
        g.add_node(fn.__name__, traced(fn.__name__)(fn))
    g.add_edge(START, "route")
    g.add_conditional_edges(
        "route",
        lambda s: (
            END
            if not s.get("plan")
            else {"query": "analyze", "status": "analyze", "policy": "knowledge", "transfer": "investigate"}[
                s["plan"]["route"]
            ]
        ),
    )
    g.add_edge("analyze", END)
    g.add_edge("knowledge", END)
    g.add_edge("investigate", "decide")
    g.add_conditional_edges("decide", lambda s: "approval" if s["status"] == "approval" else END)
    g.add_edge("approval", "commit")
    g.add_conditional_edges("commit", lambda s: "investigate" if s["status"] == "replan" else END)
    return g.compile(checkpointer=saver)


class Conflict(Exception):
    pass


def context(session):
    with db.connect() as c:
        last = c.execute(
            """SELECT id,result->'plan' AS plan FROM sp.tasks WHERE session=%s AND result ? 'plan'
         ORDER BY created DESC LIMIT 1""",
            (session,),
        ).fetchone()
    if not last:
        return {}
    raw = db.cache().get("sp:session:" + session)
    if raw:
        hit = json.loads(raw)
        if hit["id"] == last["id"]:
            return hit["plan"]
    return last["plan"]


def read_task(job):
    with db.connect() as c:
        row = c.execute("SELECT * FROM sp.tasks WHERE id=%s", (job,)).fetchone()
        if not row:
            raise LookupError("任务不存在")
        row["approvals"] = c.execute(
            "SELECT revision,stage,actor,approved,at FROM sp.approvals WHERE task=%s ORDER BY at", (job,)
        ).fetchall()
        return row


@traced("stockpilot", "chain")
async def run(job=None, question=None, session=None, action=None, requester=None):
    job = job or uuid4().hex
    start = time.perf_counter()
    async with await psycopg.AsyncConnection.connect(db.dsn(), autocommit=True) as conn:
        await conn.execute("SELECT pg_advisory_lock(hashtextextended(%s,251))", (job,))
        cur = await conn.execute(
            "SELECT session,question,result,status,requester FROM sp.tasks WHERE id=%s", (job,)
        )
        record = await cur.fetchone()
        if not record:
            if not question or action:
                raise LookupError("任务不存在")
            session = session or job
            await conn.execute(
                "INSERT INTO sp.tasks(id,session,question,requester) VALUES (%s,%s,%s,%s)",
                (job, session, question, requester),
            )
        else:
            saved, original, result, status, creator = record
            if identity.enabled() and (question or (action and "text" in action)) and requester != creator:
                raise Conflict("仅申请人可以补充原申请")
            if (session and session != saved) or (question and question != original):
                raise Conflict("幂等键已用于其他请求")
            question, session = original, saved
            if not action and status not in ("running", "failed"):
                return await asyncio.to_thread(read_task, job)
            if action:
                if status == "approval":
                    if action.get("revision") != result["revision"]:
                        raise Conflict("审批版本已过期，请重新核对")
                    if identity.enabled() and not await identity.gate(conn, job, creator, action, result):
                        return await asyncio.to_thread(read_task, job)
                elif status == "clarify":
                    if "text" not in action:
                        raise Conflict("需要补充信息")
                elif action == result.get("decision"):
                    return await asyncio.to_thread(read_task, job)
                else:
                    raise Conflict("任务当前状态不支持此操作")
        await conn.execute("SELECT pg_advisory_lock(hashtextextended(%s,252))", (session,))
        config = {"configurable": {"thread_id": job}, "recursion_limit": 32}
        try:
            async with AsyncPostgresSaver.from_conn_string(db.dsn()) as saver:
                app = workflow(saver)
                snap = await app.aget_state(config)
                if not snap.values:
                    payload = {
                        "job": job,
                        "question": question,
                        "previous": await asyncio.to_thread(context, session),
                    }
                elif snap.interrupts and action:
                    prompt = snap.interrupts[0].value
                    if prompt["status"] == "approval" and action.get("revision") != snap.values["revision"]:
                        payload = None
                    else:
                        payload = Command(resume=action)
                else:
                    payload = None
                if payload is not None or (snap.next and not snap.interrupts):
                    await app.ainvoke(payload, config)
                result = await app.aget_state(config)
                val = dict(result.values)
                if result.interrupts:
                    val.update(result.interrupts[0].value)
                val.pop("previous", None)
                if active.get() and (os.getenv("LANGFUSE_PUBLIC_KEY") or os.getenv("STOCKPILOT_LOG")):
                    val["trace_id"] = active.get()["id"]
                val["elapsed_ms"] = round((time.perf_counter() - start) * 1000)
                await conn.execute(
                    "UPDATE sp.tasks SET status=%s,result=%s,updated=now() WHERE id=%s",
                    (val["status"], Jsonb(val), job),
                )
                if "plan" in val:
                    await asyncio.to_thread(
                        db.cache().setex,
                        "sp:session:" + session,
                        1800,
                        json.dumps({"id": job, "plan": val["plan"]}),
                    )
                if val.get("order"):
                    await asyncio.to_thread(operations.rank_shortages)
                return await asyncio.to_thread(read_task, job)
        except Exception:
            await conn.execute(
                "UPDATE sp.tasks SET status='failed',updated=now() WHERE id=%s AND status='running'", (job,)
            )
            logging.getLogger(__name__).exception("任务 %s 未完成", job)
            raise
