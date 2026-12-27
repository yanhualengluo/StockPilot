"""Compile a limited Chinese metric vocabulary to parameterized, read-only queries."""

import re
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
    "cost": ("平均补发成本", "(?:平均)?补发(?:成本|费用|运费和货值)", "fen", "已批准补发的估算总费用"),
}
DIMENSIONS = {
    "all": "'全部'::text",
    "warehouse": "warehouse",
    "model": "model || ' · ' || edition",
    "category": "category",
}


class Plan(Body):
    metric: Literal["reported", "missing", "wrong", "cost"]
    dimension: Literal["all", "warehouse", "model", "category"] = "all"
    days: int = Field(default=30, ge=1, le=365, strict=True)
    category: Name | None = None
    warehouse: Name | None = None
    model: Key | None = None


def understand(q, previous, facets):
    follow = previous is not None and bool(re.search(r"^(那|再|按|改|换|只看|其中)|呢[?？]?$", q))
    fields = previous.model_dump() if follow else {}
    metric = [k for k, v in METRICS.items() if re.search(v[1], q)]
    if len(metric) > 1:
        raise ValueError("一次查询一个指标，请分别查看投诉率和确认率")
    if metric:
        fields["metric"] = metric[0]
    if "metric" not in fields:
        raise ValueError("支持缺件投诉率、确认缺件率、错件率或平均补发成本")
    rest = q
    for field, names in facets.items():
        matches = [n for n in names if n in rest]
        if len(matches) > 1:
            raise ValueError("请指定一个筛选值或按维度分组")
        if matches:
            fields[field] = matches[0]
            rest = rest.replace(matches[0], "")
    groups = {
        "warehouse": "仓库|发货仓|各仓库?|分仓库?",
        "model": "商品型号|型号|版本|款式",
        "category": "品类|类别",
        "all": "总体|合计|整体",
    }
    dims = [d for d, p in groups.items() if re.search(p, rest)]
    if len(dims) > 1:
        raise ValueError("请选择一个分组维度")
    if dims:
        fields["dimension"] = dims[0]
    elif re.search("为什么|为何|原因|分析|上升", rest) and not follow:
        fields["dimension"] = "warehouse"
    if len(re.findall(r"[0-9]+\s*[天日]|一个月|一周", rest)) > 1:
        raise ValueError("暂时只支持一个统计时间范围")
    if m := re.search(r"([0-9]+)\s*[天日]", rest):
        if not 1 <= int(m[1]) <= 365:
            raise ValueError("支持最近 1 到 365 天")
        fields["days"] = int(m[1])
    elif "一个月" in rest:
        fields["days"] = 30
    elif "一周" in rest:
        fields["days"] = 7
    # Unknown conditions must never silently broaden the query.
    words = (
        [v[1] for v in METRICS.values()]
        + list(groups.values())
        + [
            r"[0-9]+\s*[天日]|一个月|一周|最近|过去|近|上升|升高|增加|下降|突然|对比|变化|趋势|为什么|为何|原因",
            r"哪个|哪些|最高|按|排名|看看|多少|如何|怎么样|统计|查询|帮我|显示|分析|请问|只看|其中|总体|改为|换成|分组|各",
            r"[\s的了呢吗是和跟有哪看那再比查，,。.?？]+",
        ]
    )
    if re.sub("|".join(words), "", rest):
        raise ValueError("有未识别的条件，请明确最近天数、指标和仓库、品类或型号")
    return Plan(**fields)


def compile_query(plan):
    expr = DIMENSIONS[plan.dimension]
    measure = METRICS[plan.metric][2]
    where = ["signed BETWEEN %(begin)s AND %(end)s"]
    today = day()
    args = {
        "begin": today - timedelta(days=plan.days * 2 - 1),
        "end": today,
        "start": today - timedelta(days=plan.days - 1),
    }
    for field in ("category", "model", "warehouse"):
        if value := getattr(plan, field):
            where.append(f"{field}=%({field})s")
            args[field] = value
    numerator = f"count(DISTINCT order_no) FILTER(WHERE {measure})"
    denominator = "count(DISTINCT order_no)"
    if plan.metric == "cost":
        numerator, denominator = "sum(fen)", "sum(shipments)"
    scope = f"SELECT *, {expr} AS bucket FROM care.quality WHERE " + " AND ".join(where)
    sql = f"""WITH scoped AS ({scope})
        SELECT bucket, signed >= %(start)s AS current, {numerator} AS numerator,
               {denominator} AS denominator
        FROM scoped GROUP BY 1,2 ORDER BY 1,2"""
    issue = {
        "reported": "e.issue='missing'",
        "missing": "e.issue='missing' AND s.missing",
        "wrong": "e.issue='wrong' AND s.wrong",
        "cost": "TRUE",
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


def analyze(q, previous):
    with connect() as c:
        c.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        c.execute("SET LOCAL ROLE care_reader")
        c.execute("SET LOCAL search_path=pg_catalog")
        c.execute("SET LOCAL statement_timeout='3s'")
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
        key = "current" if row["current"] else "previous"
        n, d = int(row["numerator"]), int(row["denominator"])
        value = round(n / d * (0.01 if plan.metric == "cost" else 100), 2) if d else None
        groups.setdefault(row["bucket"], {"bucket": row["bucket"]})[key] = {"n": n, "d": d, "value": value}
    ordered = sorted(groups.values(), key=lambda x: x.get("current", {}).get("value") or 0, reverse=True)
    metric = METRICS[plan.metric]
    return {
        "plan": plan,
        "metric": metric[0],
        "definition": metric[3]
        + (" ÷ 补发单数，费用含货值和运费" if plan.metric == "cost" else " ÷ 同期全部签收的去重订单数"),
        "unit": "元" if plan.metric == "cost" else "%",
        "rows": ordered,
        "sql": sql,
        "params": args,
        "cases": cases,
        "breakdown": parts,
    }
