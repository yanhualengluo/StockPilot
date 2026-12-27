"""One incident concerns one expected component of a purchased line."""

from uuid import uuid4

from fastapi import HTTPException
from psycopg.types.json import Jsonb

from .. import identity
from .catalog import day
from .retrieval import match, parts, remove_product_label, rule
from .storage import connect


def conflict(text):
    raise HTTPException(409, text)


def one(c, table, key, value, lock=False):
    # Table and column names are supplied by the service, never by the request.
    row = c.execute(
        f"SELECT * FROM care.{table} WHERE {key}=%s" + (" FOR UPDATE" if lock else ""), (value,)
    ).fetchone()
    if not row:
        raise LookupError("未找到订单商品或售后工单")
    return row


def order(c, ref):
    line = one(c, "delivery", "ref", ref)
    return dict(
        line,
        parts=parts(c, line),
        policy=rule(c, line["delivered"]),
        parcels=c.execute("SELECT * FROM care.parcels WHERE ref=%s ORDER BY box", (ref,)).fetchall(),
        history=c.execute(
            """SELECT c.id,c.status,c.issue,c.code,c.claimed,r.qty,r.tracking
                FROM care.cases c LEFT JOIN care.replacements r ON r.ticket=c.id
                WHERE c.ref=%s ORDER BY c.updated DESC""",
            (ref,),
        ).fetchall(),
    )


def detail(c, key):
    case = one(c, "cases", "id", key)
    return dict(
        case,
        order=order(c, case["ref"]),
        actions=c.execute("SELECT * FROM care.actions WHERE ticket=%s ORDER BY revision", (key,)).fetchall(),
        replacement=c.execute("SELECT * FROM care.replacements WHERE ticket=%s", (key,)).fetchone(),
    )


def audit(c, key, actor):
    c.execute(
        """INSERT INTO care.actions(ticket,revision,actor,status,reason,details)
                 SELECT id,revision,%s,status,reason,proposal FROM care.cases WHERE id=%s""",
        (actor, key),
    )


def open_case(ref, problem, issue, actor, key=None, *, consultation=None, thread=None):
    key = key or uuid4().hex

    def previous(c):
        prior = c.execute("SELECT * FROM care.cases WHERE id=%s", (key,)).fetchone()
        if prior:
            if (prior["ref"], prior["problem"], prior["issue"], prior["owner_name"]) != (
                ref,
                problem,
                issue,
                actor,
            ):
                conflict("请求编号已用于其他申请")
            return detail(c, key)

    with connect() as c:
        if result := previous(c):
            return result
        line = one(c, "lines", "ref", ref)
        options = parts(c, line)
    # Do not hold a transaction during inference.
    query = remove_product_label(problem, line) if consultation else problem
    suggestion = match(query, options, issue=issue, use_model=consultation is None)
    if consultation:
        if not suggestion["code"] or suggestion["code"] != consultation["code"]:
            conflict("配件信息已变化，请重新核查")
        suggestion["consultation"] = consultation
    with connect() as c:
        if consultation:
            code = suggestion["code"]
            one(c, "lines", "ref", ref, True)
            prior = replaced(c, ref, code)
            _, part = check_part(c, ref, code, 1)
            if prior >= part["expected"]:
                conflict("已有补发覆盖该配件，请重新核实")
            status, reason, _ = inspect(c, ref, code, prior + 1, day(), lock=False)
            if status != "review":
                conflict(reason)
        inserted = c.execute(
            """INSERT INTO care.cases
          (id,ref,issue,problem,owner_name,status,reason,suggestion,opened)
          VALUES (%s,%s,%s,%s,%s,'clarify',%s,%s,%s) ON CONFLICT DO NOTHING RETURNING id""",
            (
                key,
                ref,
                issue,
                problem,
                actor,
                "请按说明书核对配件，并填写本次订单累计受影响数量。",
                Jsonb(suggestion),
                day(),
            ),
        ).fetchone()
        if not inserted:
            return previous(c)
        if thread:
            c.execute("DELETE FROM care.arrival_watch WHERE thread=%s", (thread,))
        audit(c, key, actor)
        return detail(c, key)


def check_part(c, ref, code, claimed):
    line = one(c, "delivery", "ref", ref)
    part = next((p for p in parts(c, line) if p["code"] == code), None)
    if not part:
        raise ValueError("配件不属于订单中的商品版本")
    if not 1 <= claimed <= part["expected"]:
        raise ValueError(f"请核实数量，该订单最多应有 {part['expected']} 件")
    return line, part


def replaced(c, ref, code):
    return c.execute(
        """SELECT coalesce(sum(r.qty),0) AS qty FROM care.replacements r
        JOIN care.cases t ON t.id=r.ticket WHERE t.ref=%s AND r.code=%s""",
        (ref, code),
    ).fetchone()["qty"]


def inspect(c, ref, code, claimed, today, *, lock=True):
    # All orders for the same line share this lock, including different case IDs.
    if lock:
        one(c, "lines", "ref", ref, True)
    line, part = check_part(c, ref, code, claimed)
    if not part["delivered"]:
        return "waiting", f"该配件在 {part['box']} 箱，运单 {part['tracking']} 尚未签收。", None
    if not line["delivered"]:
        return "waiting", "还有其他包裹未签收，请在全部到货后核实。", None
    prior = replaced(c, ref, code)
    qty = claimed - prior
    if qty <= 0:
        return "covered", f"已有补发记录共 {prior} 件，覆盖本次申报数量，请核对运单。", None
    policy = rule(c, line["delivered"])
    if not policy:
        return "manual", "签收日没有适用的补发政策，需人工核实。", None
    if (today - line["delivered"]).days > policy["days"]:
        return "manual", f"超过 {policy['version']} 规定的 {policy['days']} 天，需人工核实。", None
    supply = c.execute(
        """SELECT * FROM care.stock WHERE code=%s AND available>=%s
        ORDER BY unit_fen::bigint*%s+freight_fen,warehouse LIMIT 1"""
        + (" FOR UPDATE" if lock else ""),
        (code, qty, qty),
    ).fetchone()
    if not supply:
        return "manual", "单仓可用库存不足，请人工确认拆单、换货或等待补货。", None
    plan = dict(
        supply,
        qty=qty,
        prior=prior,
        total_fen=supply["unit_fen"] * qty + supply["freight_fen"],
        policy=policy["version"],
        days=policy["days"],
        box=part["box"],
        expected=part["expected"],
    )
    return "review", f"已核对全部包裹。累计申报 {claimed} 件，已补 {prior} 件，本次建议补 {qty} 件。", plan


def change(c, key, revision, actor, action, *, code=None, claimed=None, tracking=None, occurred=None):
    row = one(c, "cases", "id", key, True)
    state = row["status"]
    if revision != row["revision"]:
        conflict("工单状态已更新，请刷新后重新核对")
    if identity.enabled():
        if action in ("approve", "reject") and row["owner_name"] == actor:
            raise HTTPException(403, "申请人不能审批自己的工单")
        if action in ("confirm", "close") and row["owner_name"] != actor:
            raise HTTPException(403, "仅申请人可核对或结束本工单")
    today = day()
    plan = row["proposal"]
    if action == "confirm" and state in ("clarify", "waiting", "manual", "review"):
        state, reason, plan = inspect(c, row["ref"], code, claimed, today)
    elif action == "approve" and state == "review":
        state, reason, fresh = inspect(c, row["ref"], row["code"], row["claimed"], today)

        # A different ticket may have reserved pieces from the same bin.
        # Compare approved terms; use the locked, freshly checked balance for the write.
        def terms(proposal):
            return {k: v for k, v in proposal.items() if k not in ("version", "available")}

        if state == "review" and terms(fresh) == terms(plan):
            plan = fresh
            stock = c.execute(
                """UPDATE care.stock SET available=available-%s,version=version+1
                WHERE warehouse=%s AND code=%s AND version=%s AND available>=%s RETURNING available""",
                (plan["qty"], plan["warehouse"], row["code"], plan["version"], plan["qty"]),
            ).fetchone()
            if not stock:
                conflict("库存变化，请刷新后核实")
            c.execute(
                """INSERT INTO care.replacements(ticket,warehouse,code,qty,total_fen,approved_by,approved_on)
                VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                (key, plan["warehouse"], row["code"], plan["qty"], plan["total_fen"], actor, today),
            )
            state, reason = "allocated", "已分配库存并创建补发单，等待仓库提供运单号。"
        else:
            plan = fresh
            reason = "原方案失效，未扣库存。" + reason
    elif action == "reject" and state == "review":
        state, reason = "rejected", "审批驳回，未扣库存。"
    elif action == "close" and state in ("waiting", "clarify", "manual"):
        state, reason = "closed", "已结束核查，未生成补发单。"
    elif action == "ship" and state == "allocated":
        c.execute(
            "UPDATE care.replacements SET tracking=%s, dispatched_on=%s WHERE ticket=%s",
            (tracking, occurred or today, key),
        )
        state, reason = "shipped", "已登记补发运单 " + tracking + "，等待签收。"
    elif action == "receive" and state == "shipped":
        c.execute("UPDATE care.replacements SET received_on=%s WHERE ticket=%s", (occurred or today, key))
        state, reason = "received", "已登记补发签收，工单完成。"
    else:
        conflict("当前工单状态不允许此操作")
    c.execute(
        """UPDATE care.cases SET status=%s,reason=%s,proposal=%s,revision=revision+1,
                 code=coalesce(%s,code),claimed=coalesce(%s,claimed),updated=now() WHERE id=%s""",
        (state, reason, Jsonb(plan) if plan else None, code, claimed, key),
    )
    audit(c, key, actor)
    return detail(c, key)


def signed(c, ref, box):
    one(c, "lines", "ref", ref, True)
    if not c.execute(
        "UPDATE care.parcels SET delivered=coalesce(delivered,%s) WHERE ref=%s AND box=%s RETURNING tracking",
        (day(), ref, box),
    ).fetchone():
        raise LookupError("订单中没有该包裹")
    return order(c, ref)
