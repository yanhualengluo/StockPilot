"""One resumable, order-scoped conversation per analyst. No allocation tools."""

import asyncio
import hashlib
import json
import logging

from langchain_core.runnables import RunnableConfig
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


def pause(s: agent.State):
    item = interrupt({"status": s["history"][-1]["status"], "turn": s["turn"]})
    return agent.start(history=s["history"], **item)


def finish(s: agent.State, config: RunnableConfig):
    result = agent.finish(s)
    watch(config["configurable"]["thread_id"], s["ref"], result["history"][-1]["status"] == "waiting")
    return result


def workflow():
    g = StateGraph(agent.State)
    for node in (agent.decide, agent.act, finish, pause):
        g.add_node(node.__name__, node)
    g.add_edge(START, "decide")
    g.add_conditional_edges("decide", lambda s: "act" if s["action"] in agent.TOOLS else "finish")
    g.add_edge("act", "decide")
    g.add_edge("finish", "pause")
    g.add_edge("pause", "decide")
    return g.compile(checkpointer=checkpoints())


def config(thread):
    return {"configurable": {"thread_id": thread}, "recursion_limit": 20}


def public(state):
    return {"turn": state.get("turn", 0), "history": state.get("history", [])}


def read(ref, actor, key):
    state = workflow().get_state(config(thread_id(ref, actor, key)))
    return public(state.values)


def for_case(ref, actor, key, turn):
    chat = read(ref, actor, key)
    if not chat["history"] or chat["turn"] != turn:
        cases.conflict("诊断已更新，请刷新并核实最新结论")
    return chat["history"][-1]


def watch(thread, ref, waiting):
    with connect() as c:
        if waiting:
            c.execute(
                """INSERT INTO care.arrival_watch(thread,ref) VALUES(%s,%s)
                         ON CONFLICT(thread) DO UPDATE SET retry_after=now()""",
                (thread, ref),
            )
        else:
            c.execute("DELETE FROM care.arrival_watch WHERE thread=%s", (thread,))


def run(thread, ref, turn, message, reset=False, arrival=False):
    lock = db.cache().lock("sp:consult:" + thread, timeout=1800, blocking=False)
    if not lock.acquire():
        cases.conflict("正在处理该对话，请稍后刷新")
    try:
        app = workflow()
        cfg = config(thread)
        snap = app.get_state(cfg)
        if snap.next and not snap.interrupts:
            # Resume a checkpoint interrupted by a worker restart.
            app.invoke(None, cfg)
            snap = app.get_state(cfg)
        state = snap.values
        history = state.get("history", [])
        if arrival:
            if not history or history[-1]["status"] != "waiting":
                watch(thread, ref, False)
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
        result = app.invoke(payload, cfg)
        return public(result)
    finally:
        lock.release()


@traced("care_diagnosis", "chain")
async def ask(*, session, ref, message, turn=0, reset=False, arrival=False):
    result = await asyncio.to_thread(run, session, ref, turn, message, reset, arrival)
    latest = result["history"][-1] if result["history"] else {}
    return dict(result, trace=active.get()["id"], status=latest.get("status"), mode=latest.get("mode"))


async def resume_arrivals():
    # A watch survives restarts; only a committed final delivery triggers it.
    def ready():
        with connect() as c:
            return c.execute("""UPDATE care.arrival_watch SET retry_after=now()+interval '60 seconds'
                    WHERE thread IN (SELECT w.thread FROM care.arrival_watch w
                     WHERE retry_after<=now() AND NOT EXISTS (
                         SELECT 1 FROM care.parcels p WHERE p.ref=w.ref AND p.delivered IS NULL)
                     ORDER BY retry_after LIMIT 4 FOR UPDATE SKIP LOCKED) RETURNING thread,ref""").fetchall()

    for row in await asyncio.to_thread(ready):
        try:
            await ask(session=row["thread"], ref=row["ref"], message="系统已核实全部包裹签收", arrival=True)
        except Exception:
            logging.getLogger(__name__).exception("到货核查失败，稍后重试")


async def worker():
    while True:
        await asyncio.sleep(3)
        try:
            await resume_arrivals()
        except Exception:
            logging.getLogger(__name__).exception("到货队列暂不可用")


def discard(thread):
    lock = db.cache().lock("sp:consult:" + thread, timeout=30, blocking=False)
    if not lock.acquire():
        cases.conflict("正在处理该对话，请稍后再试")
    try:
        watch(thread, None, False)
        checkpoints().delete_thread(thread)
        return {"turn": 0, "history": []}
    finally:
        lock.release()
