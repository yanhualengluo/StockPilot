"""Compile a limited Chinese metric vocabulary to parameterized, read-only queries."""

import re
from contextlib import contextmanager
from datetime import timedelta
from typing import Literal

from pydantic import Field

from .catalog import Body, Key, Name, day
from .storage import connect

METRICS = {
    "reported": ("缺件投诉率", "(?:缺件投诉|缺件反馈|缺件申报)率?", "reported", "有缺件申报的订单"),
    "missing": (
        "缺件补发率",
        "(?:确认|实际)?(?:缺件|漏装|少件)(?:补发)?率",
        "missing",
        "已批准缺件补发的订单",
    ),
    "wrong": ("错件补发率", "(?:确认|实际)?(?:错件|错发)(?:补发)?率", "wrong", "已批准错件补发的订单"),
    "total_cost": (
        "总补发成本",
        "(?:总补发(?:成本|费用)|补发(?:成本|费用)(?:合计|总额|总计)|补发总(?:成本|费用))",
        "fen",
        "已批准补发的估算总费用",
    ),
    "cost": ("平均补发成本", "(?:平均)?补发(?:成本|费用|运费和货值)", "fen", "已批准补发的估算总费用"),
}
DIMENSIONS = {
    "all": "'全部'::text",
    "warehouse": "warehouse",
    "model": "model || ' · ' || edition",
    "category": "category",
}


class Plan(Body):
    metric: Literal["reported", "missing", "wrong", "cost", "total_cost"]
    period: Literal["rolling", "last_month"] = "rolling"
    grain: Literal["summary", "day", "week"] = "summary"
    order: Literal["value", "rise", "fall"] = "value"
    dimension: Literal["all", "warehouse", "model", "category"] = "all"
    days: int = Field(default=30, ge=1, le=365, strict=True)
    category: Name | None = None
    warehouse: Name | None = None
    model: Key | None = None


def understand(q, previous, facets):
    follow = previous is not None and bool(re.search(r"^(那|再|按|改|换|只看|其中)|呢[?？]?$", q))
    fields = previous.model_dump() if follow else {}
    rest = q
    for field, names in facets.items():
        matches = [n for n in names if n in rest]
        if len(matches) > 1:
            raise ValueError("请指定一个筛选值或按维度分组")
        if matches:
            fields[field] = matches[0]
            rest = rest.replace(matches[0], " ")

    def extract(key, patterns, error):
        nonlocal rest
        found = []
        for value, pattern in patterns.items():
            rest, count = re.subn(pattern, " ", rest)
            if count:
                found.append(value)
        if len(found) > 1:
            raise ValueError(error)
        if found:
            fields[key] = found[0]

    extract("metric", {k: v[1] for k, v in METRICS.items()}, "一次只能查询一个指标")
    if "metric" not in fields:
        raise ValueError("支持缺件投诉率、确认缺件率、错件率和补发成本")
    extract(
        "dimension",
        {
            "warehouse": "仓库|发货仓|各仓库?|分仓库?",
            "model": "商品型号|型号|版本|款式",
            "category": "品类|类别",
            "all": "总体|合计|整体",
        },
        "请选择一个分组维度",
    )
    if "dimension" not in fields and re.search("为什么|为何|原因|分析", rest):
        fields["dimension"] = "warehouse"

    periods = re.findall(r"[0-9]+\s*[天日周]|上个?月|一个月|[一两二]周", rest)
    if len(periods) > 1:
        raise ValueError("一次只能查询一个统计时间范围")
    if periods:
        period = periods[0]
        rest = rest.replace(period, " ")
        fields["period"] = "last_month" if period.startswith("上") else "rolling"
        if period.endswith("周"):
            weeks = int(period[:-1]) if period[0].isdigit() else (1 if period == "一周" else 2)
            fields["days"] = weeks * 7
        else:
            fields["days"] = int(period[:-1]) if period[0].isdigit() else 30
        if not 1 <= fields["days"] <= 365:
            raise ValueError("支持最近 1 到 365 天")
    if re.search("趋势|走势", rest):
        fields["grain"] = "day"
    extract(
        "grain",
        {"day": "每天|按天|逐日|每日|按日", "week": "每周|按周|逐周", "summary": "汇总"},
        "请选择一种时间粒度",
    )
    extract(
        "order",
        {"rise": "上升|升高|增加|上涨|涨幅", "fall": "下降|降低|减少|下跌|降幅", "value": "最高|排名"},
        "请选择一种排序方式",
    )
    # Residual conditions cannot silently broaden the result.
    words = (
        r"最近|过去|近|突然|对比|变化|趋势|走势|为什么|为何|原因|最多|最大|"
        r"哪个|哪些|哪|按|看看|多少|如何|怎么样|统计|查询|帮我|显示|分析|请问|只看|其中|改为|换成|分组|各|"
        r"[\s的了呢吗是和跟有看那再比查，,。.?？]+"
    )
    if re.sub(words, "", rest):
        raise ValueError("有未识别的条件，请明确时间、指标和仓库、品类或型号")
    return Plan(**fields)


def window(plan, today):
    if plan.period == "last_month":
        end = today.replace(day=1) - timedelta(days=1)
        start = end.replace(day=1)
        begin = (start - timedelta(days=1)).replace(day=1)
    else:
        end = today
        start = end - timedelta(days=plan.days - 1)
        begin = start - timedelta(days=plan.days)
    return {"begin": begin, "start": start, "end": end}


def scoped_orders(plan, bucket=None):
    expr = DIMENSIONS[plan.dimension]
    where = ["signed BETWEEN %(begin)s AND %(end)s"]
    args = window(plan, day())
    for field in ("category", "model", "warehouse"):
        if value := getattr(plan, field):
            where.append(f"{field}=%({field})s")
            args[field] = value
    if bucket is not None:
        where.append(f"({expr})=%(bucket)s")
        args["bucket"] = bucket
    return f"SELECT *, {expr} AS bucket FROM care.quality WHERE " + " AND ".join(where), args


def compile_query(plan):
    scope, args = scoped_orders(plan)
    measure = METRICS[plan.metric][2]
    numerator = f"count(DISTINCT order_no) FILTER(WHERE {measure})"
    denominator = "count(DISTINCT order_no)"
    if plan.metric in ("cost", "total_cost"):
        numerator, denominator = "sum(fen)", "sum(shipments)"
    sql = f"""WITH scoped AS ({scope})
        SELECT bucket, signed >= %(start)s AS current, {numerator} AS numerator,
               {denominator} AS denominator, NULL::date AS point
        FROM scoped GROUP BY 1,2"""
    if plan.grain != "summary":
        point = "signed" if plan.grain == "day" else "greatest(%(start)s, date_trunc('week',signed)::date)"
        sql += f"""
        UNION ALL
        SELECT bucket, true, {numerator}, {denominator}, {point}
        FROM scoped WHERE signed >= %(start)s GROUP BY 1,5"""
    sql += " ORDER BY 1,2,5"
    issue = {
        "reported": "e.issue='missing'",
        "missing": "e.issue='missing' AND s.missing",
        "wrong": "e.issue='wrong' AND s.wrong",
        "cost": "TRUE",
        "total_cost": "TRUE",
    }[plan.metric]
    approved = "" if plan.metric == "reported" else "AND e.status IN ('allocated','shipped','received')"
    linked = f"""WITH scoped AS ({scope}), linked AS (
        SELECT s.bucket,s.model,s.edition,s.order_no,e.*
        FROM scoped s JOIN care.evidence e ON s.ref=e.ref
        WHERE s.signed >= %(start)s AND {issue} {approved}
    )"""
    evidence = (
        linked
        + """
        SELECT * FROM (SELECT *,row_number() OVER (
        PARTITION BY bucket ORDER BY opened DESC,id) AS pos FROM linked) q
        WHERE pos<=25 ORDER BY opened DESC,id"""
    )
    # Count affected orders before limiting the representative records shown in the UI.
    breakdown = (
        linked
        + """
        SELECT bucket,model,edition,code,part,count(DISTINCT order_no) AS orders,
               count(DISTINCT order_no) FILTER (WHERE waited) AS waited
        FROM linked GROUP BY 1,2,3,4,5
        ORDER BY orders DESC,bucket,model,edition,code"""
    )
    return sql, evidence, breakdown, args


@contextmanager
def reader():
    with connect() as c:
        c.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        c.execute("SET LOCAL ROLE care_reader")
        c.execute("SET LOCAL search_path=pg_catalog")
        c.execute("SET LOCAL statement_timeout='3s'")
        yield c


def analyze(q, previous):
    with reader() as c:
        facets = c.execute("""SELECT array_agg(DISTINCT category) category,
                   array_agg(DISTINCT warehouse) warehouse,array_agg(DISTINCT model) model
                   FROM care.quality""").fetchone()
        plan = understand(q, previous, {k: v or [] for k, v in facets.items()})
        sql, examples, breakdown, args = compile_query(plan)
        rows = c.execute(sql, args).fetchall()
        cases = c.execute(examples, args).fetchall()
        parts = c.execute(breakdown, args).fetchall()
    groups = {}
    for row in rows:
        group = groups.setdefault(row["bucket"], {"bucket": row["bucket"], "series": []})
        n, d = int(row["numerator"]), int(row["denominator"])
        if plan.metric == "total_cost":
            value = n / 100
        elif d:
            value = round(n / d / 100 if plan.metric == "cost" else n * 100 / d, 2)
        else:
            value = None
        point = {"n": n, "d": d, "value": value}
        if row["point"]:
            group["series"].append(dict(point, start=row["point"]))
        else:
            group["current" if row["current"] else "previous"] = point

    def rank(group):
        now = group.get("current", {}).get("value")
        prior = group.get("previous", {}).get("value")
        if plan.order == "value":
            return now if now is not None else -1
        if now is None or prior is None:
            return 0
        return round(now - prior if plan.order == "rise" else prior - now, 2)

    ordered = sorted(groups.values(), key=rank, reverse=True)
    if plan.order != "value":
        ordered = [r for r in ordered if rank(r) > 0]
        included = {r["bucket"] for r in ordered}
        cases = [r for r in cases if r["bucket"] in included]
        parts = [r for r in parts if r["bucket"] in included]

    metric = METRICS[plan.metric]
    suffix = {"total_cost": "，含货值和运费", "cost": " ÷ 补发单数，费用含货值和运费"}
    return {
        "plan": plan,
        "metric": metric[0],
        "definition": metric[3] + suffix.get(plan.metric, " ÷ 同期全部签收的去重订单数"),
        "unit": "元" if plan.metric in suffix else "%",
        "rows": ordered,
        "sql": sql,
        "params": args,
        "cases": cases,
        "breakdown": parts,
    }
