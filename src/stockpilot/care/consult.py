"""One resumable, order-scoped conversation per analyst. No allocation tools."""

import asyncio
import hashlib
import json
import logging
from contextlib import contextmanager

from fastapi import HTTPException
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command, interrupt

from .. import db, identity
from ..observability import active, traced
from . import cases
from . import diagnosis as agent
from .storage import checkpoints, connect


def thread_id(ref, actor, key):
    scope = json.dumps([identity.tenant(), actor, ref, key])
    return "care-" + hashlib.sha256(scope.encode()).hexdigest()


@contextmanager
def locked(thread):
    lock = db.cache().lock("sp:consult:" + thread, timeout=180, blocking=False)
    if not lock.acquire():
        cases.conflict("正在处理该对话，请稍后刷新")
    try:
        yield
    finally:
        lock.release()


def pause(s: agent.State):
    item = interrupt({"status": s["history"][-1]["status"], "turn": s["turn"]})
    return agent.start(history=s["history"], topic=s.get("topic"), **item)


def sync_followup(c, thread, values, owner, key):
    topic = values.get("topic") or {}
    if not topic.get("phase"):
        c.execute("DELETE FROM care.arrival_watch WHERE thread=%s", (thread,))
        return
    c.execute(
        """INSERT INTO care.arrival_watch AS w(thread,ref,owner_name,session_key,stage,boxes,turn)
           VALUES (%s,%s,%s,%s,%s,%s,%s)
           ON CONFLICT(thread) DO UPDATE SET
            owner_name=coalesce(excluded.owner_name,w.owner_name),
            session_key=coalesce(excluded.session_key,w.session_key),
            stage=excluded.stage, boxes=excluded.boxes, turn=excluded.turn,
            attempts=0, retry_after=now(), changed=now()""",
        (thread, values["ref"], owner, key, topic["phase"], topic["boxes"], values["turn"]),
    )


def workflow(owner=None, key=None):
    g = StateGraph(agent.State)
    for node in (agent.decide, agent.act, agent.finish, pause):
        g.add_node(node.__name__, node)
    g.add_edge(START, "decide")
    g.add_conditional_edges("decide", lambda s: "act" if s["action"] in agent.TOOLS else "finish")
    g.add_edge("act", "decide")
    g.add_edge("finish", "pause")
    g.add_edge("pause", "decide")
    saver = checkpoints(lambda c, thread, values: sync_followup(c, thread, values, owner, key))
    return g.compile(checkpointer=saver)


def config(thread):
    return {"configurable": {"thread_id": thread}, "recursion_limit": 20}


def public(state):
    return {"turn": state.get("turn", 0), "history": state.get("history", [])}


def read(ref, actor, key):
    # get_state also applies pending writes, which can predate a failed checkpoint.
    saved = checkpoints().get(config(thread_id(ref, actor, key)))
    return public(saved["channel_values"] if saved else {})


def open_from_chat(ref, actor, key, turn, problem, issue, request_id):
    thread = thread_id(ref, actor, key)
    with locked(thread):
        chat = read(ref, actor, key)
        if not chat["history"] or chat["turn"] != turn:
            cases.conflict("诊断已更新，请刷新并核实最新结论")
        note = chat["history"][-1]
        if note["status"] != "candidate" or note.get("issue") != issue or note["query"] != problem:
            cases.conflict("请按已核实的诊断信息建单，或重新手动填写")
        return cases.open_case(ref, problem, issue, actor, request_id, consultation=note, thread=thread)


def run(thread, ref, turn, message, reset=False, arrival=False, owner=None, key=None):
    with locked(thread):
        app = workflow(owner, key)
        cfg = config(thread)
        snap = app.get_state(cfg)
        if snap.metadata and not snap.interrupts:
            # A completed turn always pauses. Pending writes can leave next empty.
            app.invoke(None, cfg, durability="sync")
            snap = app.get_state(cfg)
        state = snap.values
        history = state.get("history", [])
        if arrival:
            waiting = state.get("topic", {}).get("phase") == "waiting"
            if (
                not history
                or (turn and turn != state["turn"])
                or not (waiting or history[-1]["status"] == "waiting")
            ):
                with connect() as c:
                    c.execute(
                        "DELETE FROM care.arrival_watch WHERE thread=%s AND turn=%s AND stage='waiting'",
                        (thread, turn),
                    )
                return public(state)
        elif turn != state.get("turn", 0):
            if history and turn + 1 == state["turn"] and history[-1]["message"] == message:
                return public(state)
            cases.conflict("对话已更新，请刷新后继续")
        if not history:
            with connect() as c:
                cases.one(c, "lines", "ref", ref)
        item = {"message": message, "reset": reset, "arrival": arrival}
        payload = (
            Command(resume=item)
            if history
            else dict(ref=ref, turn=0, history=[], **agent.start(history=[], **item))
        )
        return public(app.invoke(payload, cfg, durability="sync"))


@traced("care_diagnosis", "chain")
async def ask(*, session, ref, message, turn=0, reset=False, arrival=False, owner=None, key=None):
    result = await asyncio.to_thread(run, session, ref, turn, message, reset, arrival, owner, key)
    latest = result["history"][-1] if result["history"] else {}
    return dict(result, trace=active.get()["id"], status=latest.get("status"), mode=latest.get("mode"))


def inbox(c, actor):
    return c.execute(
        """SELECT ref,session_key AS key,stage,boxes,turn,attempts,changed
           FROM care.arrival_watch WHERE owner_name=%s AND session_key IS NOT NULL
           ORDER BY changed DESC""",
        (actor,),
    ).fetchall()


def retry(thread):
    with locked(thread), connect() as c:
        if not c.execute(
            """UPDATE care.arrival_watch SET stage='waiting',attempts=0,
                           retry_after=now(),changed=now() WHERE thread=%s AND stage='failed'""",
            (thread,),
        ).rowcount:
            cases.conflict("任务状态已改变，请刷新跟进列表")
    return {"stage": "waiting"}


def ready(ref):
    with connect() as c:
        return c.execute(
            """UPDATE care.arrival_watch SET retry_after=now()+interval '60 seconds'
                WHERE thread IN (SELECT w.thread FROM care.arrival_watch w
                 WHERE stage='waiting' AND retry_after<=now() AND (%(ref)s::text IS NULL OR ref=%(ref)s)
                   AND NOT EXISTS (SELECT 1 FROM care.parcels p WHERE p.ref=w.ref
                      AND (cardinality(w.boxes)=0 OR p.box=ANY(w.boxes)) AND p.delivered IS NULL)
                 ORDER BY retry_after LIMIT 4 FOR UPDATE SKIP LOCKED)
                RETURNING thread,ref,turn""",
            {"ref": ref},
        ).fetchall()


def record_failure(row, busy):
    with connect() as c:
        c.execute(
            """UPDATE care.arrival_watch SET
                    attempts=attempts+%(count)s,changed=now(),
                    stage=CASE WHEN attempts+%(count)s>=3 THEN 'failed' ELSE 'waiting' END,
                    retry_after=now()+interval '5 seconds' * power(2,attempts)
                    WHERE thread=%(thread)s AND turn=%(turn)s AND stage='waiting'""",
            dict(row, count=0 if busy else 1),
        )


async def resume_arrivals(ref=None):
    for row in await asyncio.to_thread(ready, ref):
        try:
            await ask(
                session=row["thread"],
                ref=row["ref"],
                turn=row["turn"],
                message="系统已核实待查包裹签收",
                arrival=True,
            )
        except Exception as exc:
            busy = isinstance(exc, HTTPException) and exc.status_code == 409
            if not busy:
                logging.getLogger(__name__).exception("到货核查失败")
            await asyncio.to_thread(record_failure, row, busy)


async def worker():
    while True:
        await asyncio.sleep(3)
        try:
            await resume_arrivals()
        except Exception:
            logging.getLogger(__name__).exception("到货队列暂不可用")


def discard(thread):
    with locked(thread), connect() as c, c.transaction():
        PostgresSaver(c).delete_thread(thread)
        c.execute("DELETE FROM care.arrival_watch WHERE thread=%s", (thread,))
        return {"turn": 0, "history": []}
