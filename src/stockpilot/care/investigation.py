"""Investigate increases in missing-part reports within a single read-only snapshot."""

import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import Annotated

from pydantic import Field

from ..observability import traced
from . import harness
from .analysis import Plan, reader, scoped_orders
from .catalog import Body
from .retrieval import model_name

MAX_STEPS = 5
MAX_RECORDS = 50_000
WAREHOUSE = "对比发货仓"
MODEL = "对比型号版本"
PARCEL = "核对分箱签收"
PART = "追查补发配件"
UNKNOWN = "核对未识别配件"
PROMPT = """你负责调查家具缺件投诉率上升，每次只选一个可用工具。先定位可比较的仓库或型号版本，
再核对具体线索。分箱签收可以验证投诉时对应箱是否未到。已批准补发集中时追查配件。
未识别订单集中时查编号。上一步线索不足以解释涨幅时，换一个方向验证。只返回工具名。"""


class Request(Body):
    plan: Plan
    bucket: Annotated[str, Field(min_length=1, max_length=128)] | None = None


@dataclass(frozen=True)
class Rates:
    now: int
    prior: int
    reports: int
    previous: int

    def excess(self, n, p):
        """Order difference at current volume, using the previous rate as the reference."""
        return Fraction(n * self.prior - p * self.now, self.prior)

    @property
    def change(self):
        return self.excess(self.reports, self.previous) if self.now and self.prior else None

    def points(self):
        def point(n, d):
            return {"n": n, "d": d, "value": round(100 * n / d, 2) if d else None}

        return {"current": point(self.reports, self.now), "previous": point(self.previous, self.prior)}


def snapshot(body):
    if body.plan.metric != "reported":
        raise ValueError("调查仅支持缺件投诉率")
    scope, args = scoped_orders(body.plan, body.bucket)
    totals = """
        count(DISTINCT order_no) FILTER (WHERE signed >= %(start)s) AS now,
        count(DISTINCT order_no) FILTER (WHERE signed < %(start)s) AS prior,
        count(DISTINCT order_no) FILTER (WHERE signed >= %(start)s AND reported) AS reports,
        count(DISTINCT order_no) FILTER (WHERE signed < %(start)s AND reported) AS previous"""
    with reader() as c:
        base = Rates(**c.execute(f"WITH s AS ({scope}) SELECT {totals} FROM s", args).fetchone())
        if base.change is None or base.change <= 0:
            return args, base, {}, []
        # Bound materialization without sampling. Release the pooled connection before inference.
        params = {**args, "limit": MAX_RECORDS + 1}
        groups = c.execute(
            f"""WITH s AS ({scope})
            SELECT warehouse, model || ' · ' || edition AS variant, {totals}
            FROM s GROUP BY GROUPING SETS ((warehouse),(model,edition),(warehouse,model,edition))
            LIMIT %(limit)s""",
            params,
        ).fetchall()
        rows = c.execute(
            f"""WITH s AS ({scope})
            SELECT s.order_no, s.warehouse, s.model || ' · ' || s.edition AS variant,
                   s.signed >= %(start)s AS current, e.id,e.code,e.part,e.box,e.opened,
                   e.box_signed,e.other_box_before,e.approved
            FROM s JOIN care.complaint_checks e USING(ref)
            ORDER BY e.opened DESC, e.id LIMIT %(limit)s""",
            params,
        ).fetchall()
    if max(len(groups), len(rows)) > MAX_RECORDS:
        raise ValueError("调查范围过大，请缩短时段或选定一个分组")
    rates = {
        (g["warehouse"], g["variant"]): Rates(g["now"], g["prior"], g["reports"], g["previous"])
        for g in groups
    }
    return args, base, rates, rows


def compare(groups, focus, axis):
    """Rank increases among comparable groups; new groups have no previous rate."""
    candidates = []
    for key, rates in groups.items():
        if key[axis] is None or key[1 - axis] != focus[1 - axis]:
            continue
        if rates.change is not None and rates.change > 0:
            candidates.append((rates.change, key, rates))
    return max(candidates, default=None)


def by_order(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["order_no"]].append(row)
    return result


def late(r):
    return r["other_box_before"] and r["box_signed"] and r["opened"] < r["box_signed"] and not r["approved"]


def split_orders(rows):
    # All missing claims on the order must support the same chronology.
    return [claims[0] for claims in by_order(rows).values() if all(late(r) for r in claims)]


def count_orders(rows):
    current = {r["order_no"] for r in rows if r["current"]}
    previous = {r["order_no"] for r in rows if not r["current"]}
    return len(current), len(previous)


def check(action, rows, rates):
    if action == PARCEL:
        matched = split_orders(rows)
        label = "投诉时已签收其他箱，所缺配件所在箱之后才签收，且未批准补发"
        suggestion = "核对分箱通知和收齐后的客服回访，确认是否还缺件。"
    elif action == UNKNOWN:
        matched = [claims[0] for claims in by_order(rows).values() if all(not r["code"] for r in claims)]
        label = "缺件工单均未确认配件编号"
        suggestion = "请客服补录配件标签和实收数量，再核对装箱清单。"
    else:
        parts = defaultdict(list)
        for r in rows:
            if r["approved"] and r["box"]:
                parts[(r["variant"], r["code"], r["box"])].append(r)
        key = max(parts, key=lambda k: rates.excess(*count_orders(parts[k])))
        matched = parts[key]
        variant, code, box = key
        label = f"{variant} 的{matched[0]['part']}（{code}，{box} 箱）已批准补发"
        suggestion = f"抽查 {variant} 的 {code} 装箱记录及客户实收照片，核实是否漏装。"
    n, p = count_orders(matched)
    delta = rates.excess(n, p)
    tickets = {}
    for r in matched:
        if r["current"]:
            tickets.setdefault(r["order_no"], r["id"])
            if len(tickets) == 3:
                break
    return {
        "label": label,
        "current": n,
        "previous": p,
        "tickets": list(tickets.values()),
        "suggestion": suggestion,
        "excess": delta,
    }


@traced("care_investigation", "chain")
async def run(body: Request):
    return await asyncio.to_thread(investigate, body)


def investigate(body: Request):
    return examine(snapshot(body))


def examine(data, *, replay=None):
    """Replay is internal only. Apply the same tool guards to a frozen set of facts."""
    args, rates, groups, rows = data
    steps, history = [], []
    usage = {"calls": 0}
    started = time.time()
    mode = "model" if model_name() else "rules"
    overall = rates
    focus = (None, None)
    excluded = set()
    leads = []
    stop = "exhausted"

    def finish(status, title, next_step, lead=None, tickets=None):
        if replay is not None and len(replay) != len(steps):
            raise ValueError("轨迹包含无法执行的步骤")
        return {
            "status": status,
            "title": title,
            "next": next_step,
            "trace": harness.run_id(),
            "stop": stop,
            "lead": lead,
            "tickets": tickets or [],
            "period": args,
            "overall": overall.points(),
            "focus": [x for x in focus if x],
            "rates": rates.points(),
            "steps": steps,
            "mode": mode if usage["calls"] or any(s["source"] == "rules" for s in steps) else "direct",
            "usage": usage,
        }

    if rates.change is None:
        stop = "insufficient"
        return finish("insufficient", "两期签收订单不足，无法对比", "请扩大时间范围或取消分组筛选。")
    if rates.change <= 0:
        stop = "stable"
        return finish("stable", "缺件投诉率没有上升", "无需继续调查本期涨幅。")

    for index in range(MAX_STEPS):
        scope = [x for x in focus if x]
        used = {s["tool"] for s in steps if s["scope"] == scope}
        options = []
        # A narrower scope needs at least one remaining step to verify a hypothesis.
        if index + 1 < MAX_STEPS:
            for axis, tool in enumerate((WAREHOUSE, MODEL)):
                if (
                    not focus[axis]
                    and sum(k[axis] is not None and k[1 - axis] == focus[1 - axis] for k in groups) > 1
                ):
                    options.append(tool)
        if any(r["box"] for r in rows):
            options.append(PARCEL)
        if any(r["approved"] and r["box"] for r in rows):
            options.append(PART)
        if any(not r["code"] for r in rows):
            options.append(UNKNOWN)
        options = [a for a in options if a not in used and a not in excluded]
        if not options:
            break
        counts = {
            **rates.points(),
            "已批准补发订单": count_orders([r for r in rows if r["approved"]])[0],
            "有未识别配件的订单": count_orders([r for r in rows if not r["code"]])[0],
        }
        if replay is None:
            action, mode, source = harness.choose(
                options,
                PROMPT,
                {"当前范围": counts, "已核查": history, "可用工具": options},
                mode=mode,
                usage=usage,
                started=started,
                limit=MAX_STEPS,
                default=lambda choices=options: choices[0],
            )
        else:
            if index >= len(replay):
                raise ValueError("调查轨迹缺少步骤")
            action, source = replay[index], "replay"
        step = {"tool": action, "source": source, "scope": scope}
        observation = {"工具": action, "分组层级": len(scope)}
        with harness.read(action, allowed=options, steps=steps, limit=MAX_STEPS, scope=scope, source=source):
            if action in (WAREHOUSE, MODEL):
                axis = int(action == MODEL)
                best = compare(groups, focus, axis)
                if best:
                    _, focus, rates = best
                    rows = [r for r in rows if (r["warehouse"], r["variant"])[axis] == focus[axis]]
                    step.update(label=focus[axis], rates=rates.points())
                else:
                    step.update(label="没有可对比且投诉率上升的子组，继续核对原范围。")
                observation.update({"找到上升分组": bool(best), **rates.points()})
            else:
                hit = check(action, rows, rates)
                step.update({k: hit[k] for k in ("label", "current", "previous")})
                if hit["excess"] > 0:
                    leads.append((focus, rates, action, hit))
                if action == PARCEL and not any(late(r) for r in rows):
                    excluded.add(PARCEL)
                observation.update({"本期匹配订单": hit["current"], "上期匹配订单": hit["previous"]})
                if hit["excess"] >= rates.change:
                    stop = "covered"
        steps.append(step)
        history.append(observation)
        if stop == "covered":
            break
    else:
        stop = "budget"

    if not leads:
        return finish(
            "inconclusive", "现有记录不足以定位涨幅", "抽查本期缺件工单的签收凭证、开箱照片和处理记录。"
        )

    # Never apply parent counts to a child denominator, or lose a lead on empty drill-down.
    focus, rates, action, hit = max(leads, key=lambda item: item[3]["excess"])
    title = {PARCEL: "优先核实分箱到货", PART: "优先抽查补发集中的配件", UNKNOWN: "优先补齐配件编号"}[action]
    lead = {k: hit[k] for k in ("label", "current", "previous")}

    def residual(base):
        return Rates(base.now, base.prior, base.reports - hit["current"], base.previous - hit["previous"])

    lead.update(tool=action, residual=residual(rates).points(), overall_residual=residual(overall).points())
    if residual(overall).change <= 0:
        explanation = "两期分别扣除这类投诉后，原查询范围内的投诉率不再上升。"
    elif residual(rates).change <= 0:
        explanation = "这类订单可解释分组内的涨幅，但原查询范围内仍有其他增量。"
    else:
        explanation = "这类订单只覆盖部分涨幅。"
    return finish("lead", title, explanation + hit["suggestion"], lead, hit["tickets"])
