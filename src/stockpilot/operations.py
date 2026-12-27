"""Stock transfers. PostgreSQL owns inventory. Redis serves projections and asynchronous notices."""

import asyncio
import logging
from uuid import uuid4

from . import wms
from .db import WH, cache, connect
from .policy import edition

LIMIT_SCRIPT = """
local capacity, period = tonumber(ARGV[1]), tonumber(ARGV[2])
local clock = redis.call('TIME')
local now = clock[1] * 1000 + math.floor(clock[2] / 1000)
local state = redis.call('HMGET', KEYS[1], 'balance', 'at')
local at = tonumber(state[2]) or now
-- Each request costs one period of credit. Retain partial refills.
local balance = math.min(capacity * period, (tonumber(state[1]) or capacity * period)
                        + math.max(0, now - at) * capacity)
if balance < period then return 0 end
redis.call('HSET', KEYS[1], 'balance', balance - period, 'at', math.max(now, at))
redis.call('PEXPIRE', KEYS[1], period)
return 1
"""


def permitted(identity, maximum=60, period_ms=60000):
    return bool(cache().eval(LIMIT_SCRIPT, 1, "sp:limit:v2:" + identity, maximum, period_ms))


def rank_shortages():
    with connect() as c, cache().pipeline(transaction=True) as p:
        c.execute("SELECT pg_advisory_xact_lock(7624990)")
        rows = c.execute("SELECT wh,sku,shortage FROM sp.stock WHERE shortage>0")
        ranking = {f"{r['wh']}:{r['sku']}": r["shortage"] for r in rows}
        p.delete("sp:short")
        if ranking:
            p.zadd("sp:short", ranking)
        p.execute()


def top():
    return [key.decode() for key in cache().zrevrange("sp:short", 0, 9)]


def source_rank(row, dest, need, policy):
    capacity = max(0, row["surplus"] - policy["buffer"])
    qty = min(need, capacity, policy["limit"])
    return qty, row["region"] == dest["region"], capacity, row["wh"]


def supply_options(plan, stocks, dest, need, policy):
    return [
        source_rank(r, dest, need, policy)
        for r in stocks.values()
        if r["wh"] != plan.wh
        and (not plan.source or plan.source == r["wh"])
        and r["surplus"] > policy["buffer"]
    ]


def assess(plan, rows, policy, first):
    """Snapshot capacity across eligible locations. It reserves nothing."""
    stocks = {r["wh"]: r for r in rows if r["sku"] == plan.sku}
    dest = stocks[plan.wh]
    need = min(plan.requested or dest["shortage"], dest["shortage"])
    options = supply_options(plan, stocks, dest, need, policy)
    capacity = sum(cap for _, _, cap, _ in options)
    covered = min(need, capacity)
    return {
        "target": plan.wh,
        "sku": plan.sku,
        "incoming": dest["incoming"],
        "shortage": dest["shortage"],
        "need": need,
        "covered": covered,
        "uncovered": need - covered,
        "first_source": first.get("source"),
        "first_qty": first.get("qty", 0),
        "limit": policy["limit"],
        "policy": policy["version"],
    }


def suggest(plan, rows, policy):
    stocks = {r["wh"]: r for r in rows if r["sku"] == plan.sku}
    dest = stocks.get(plan.wh)
    if not dest:
        return {"reason": "请提供有效的目标仓和商品。"}
    if not dest["shortage"]:
        return {"reason": "目标仓可用量与在途量已覆盖安全库存，无需调入。"}
    if not policy:
        return {"reason": "未找到生效的调拨规则，暂停创建建议。"}
    need = min(plan.requested or dest["shortage"], dest["shortage"], policy["limit"])
    options = supply_options(plan, stocks, dest, need, policy)
    if not options:
        return {"reason": "没有满足安全库存和缓冲要求的调出仓，建议采购补货。"}
    qty, local, capacity, source = max(options)
    src = stocks[source]
    return {
        "source": source,
        "target": plan.wh,
        "source_version": src["version"],
        "target_version": dest["version"],
        "sku": plan.sku,
        "product": dest["product"],
        "qty": qty,
        "shortage": dest["shortage"],
        "capacity": capacity,
        "policy": policy["version"],
        "limit": policy["limit"],
        "buffer": policy["buffer"],
        "source_available": src["available"],
        "source_safety": src["safety"],
        "destination_available": dest["available"],
        "incoming": dest["incoming"],
        "target_safety": dest["safety"],
        "reason": ("同区域优先。" if local else "跨区域补货。")
        + f"调入后预计仍缺 {dest['shortage'] - qty} 件。",
    }


def record(c, transfer, action, actor):
    msg = f"{transfer['id']} · {WH[transfer['source']]} → {WH[transfer['target']]} · {transfer['sku']} × {transfer['qty']} · {action}"
    created = c.execute(
        "INSERT INTO sp.events(transfer,action,message,actor) VALUES (%s,%s,%s,%s) RETURNING id",
        (transfer["id"], action, msg, actor),
    ).fetchone()
    wms.enqueue(c, created["id"])


def dispatch(job, plan, proposal, revision, actor):
    """None means stale. A changed proposal always requires fresh approval."""
    if plan.route != "transfer":
        raise ValueError("只有调拨申请可以发货")
    with connect() as c:
        c.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,851))", (job,))
        saved = c.execute("SELECT id FROM sp.transfers WHERE task=%s", (job,)).fetchone()
        if saved:
            return saved["id"]
        rows = c.execute(
            """SELECT * FROM sp.stock WHERE sku=%s AND wh IN (%s,%s)
            ORDER BY wh FOR UPDATE""",
            (plan.sku, proposal["source"], proposal["target"]),
        ).fetchall()
        current = suggest(plan, rows, edition())
        if current != proposal:
            return None
        qty = proposal["qty"]
        c.execute(
            """UPDATE sp.inventory SET on_hand=on_hand-%s,version=version+1
             WHERE wh=%s AND sku=%s""",
            (qty, proposal["source"], plan.sku),
        )
        c.execute(
            """UPDATE sp.inventory SET incoming=incoming+%s,version=version+1
             WHERE wh=%s AND sku=%s""",
            (qty, proposal["target"], plan.sku),
        )
        row = c.execute(
            """INSERT INTO sp.transfers(id,task,sku,source,target,qty,revision,policy,reviewer,status)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,'in_transit') RETURNING *""",
            (
                "TR-" + uuid4().hex[:12].upper(),
                job,
                plan.sku,
                proposal["source"],
                proposal["target"],
                qty,
                revision,
                proposal["policy"],
                actor,
            ),
        ).fetchone()
        record(c, row, "已发货", actor)
        return row["id"]


def receive(code, actor):
    with connect() as c:
        r = c.execute("SELECT * FROM sp.transfers WHERE id=%s FOR UPDATE", (code,)).fetchone()
        if not r:
            raise LookupError("未找到调拨单")
        if r["status"] == "received":
            return r
        c.execute(
            """UPDATE sp.inventory SET incoming=incoming-%s,on_hand=on_hand+%s,version=version+1
                  WHERE wh=%s AND sku=%s""",
            (r["qty"], r["qty"], r["target"], r["sku"]),
        )
        row = c.execute(
            "UPDATE sp.transfers SET status='received',received=now() WHERE id=%s RETURNING *", (code,)
        ).fetchone()
        record(c, row, "已签收", actor)
        return row


def consume():
    # PostgreSQL cursor advances only with the notification insert. Events may be redelivered.
    with connect() as c:
        c.execute("SELECT pg_advisory_xact_lock(7624989)")
        pos = c.execute("SELECT pos FROM sp.offsets WHERE name='notice'").fetchone()
        batch = cache().xread({"sp:notices": pos["pos"] if pos else "0-0"}, count=128)
        for _, items in batch:
            for seq, fields in items:
                c.execute(
                    """INSERT INTO sp.notifications(event_id,message)
                         SELECT id,message FROM sp.events WHERE id=%s ON CONFLICT DO NOTHING""",
                    (int(fields[b"id"]),),
                )
            c.execute(
                """INSERT INTO sp.offsets VALUES ('notice',%s)
                    ON CONFLICT(name) DO UPDATE SET pos=EXCLUDED.pos""",
                (items[-1][0].decode(),),
            )


def publish():
    with connect() as c:
        pending = c.execute("""SELECT id FROM sp.events WHERE NOT published
                       ORDER BY id LIMIT 100 FOR UPDATE SKIP LOCKED""").fetchall()
        if pending:
            rank_shortages()
        for r in pending:
            cache().xadd("sp:notices", {"id": r["id"]})
            c.execute("UPDATE sp.events SET published=true WHERE id=%s", (r["id"],))
    consume()


async def worker():
    while True:
        try:
            await asyncio.to_thread(publish)
            await asyncio.to_thread(wms.push)
        except Exception:
            logging.getLogger(__name__).exception("通知投递失败，等待重试")
        await asyncio.sleep(1)
