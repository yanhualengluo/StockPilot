import os
from typing import Literal

import httpx
import psycopg
import sqlglot
from pydantic import BaseModel, ConfigDict, Field
from sqlglot import exp

from .db import connect
from .llm import complete
from .search import lexical

METRICS = {
    "available": ("可用库存", "可用量|可售|可用|能卖"),
    "on_hand": ("在库量", "现存量|在库|库存总量|实物库存|总库存"),
    "reserved": ("锁定量", "预留|占用|冻结|锁定"),
    "incoming": ("在途量", "在途|待签收|待入库"),
    "safety": ("安全库存", "安全线|安全水位"),
    "shortage": ("缺货量", "缺货|缺口|短缺|缺多少|补货量|需补"),
    "surplus": ("超安全库存量", "富余|超储|余量|过剩"),
}
GROUPS = {"all": "合计", "warehouse": "按仓库", "product": "按商品", "category": "按品类", "region": "按区域"}
ROUTES = {
    "query": "查询库存指标和排名",
    "policy": "查制度、审批流程和口径",
    "assess": "采购前只读核查，能否从其他仓补足，仍缺多少，不申请调拨",
    "transfer": "为缺货仓申请调拨建议",
    "status": "查看调拨单状态",
}


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    route: Literal["query", "policy", "transfer", "assess", "status"]
    metric: Literal["available", "on_hand", "reserved", "incoming", "safety", "shortage", "surplus"] = (
        "available"
    )
    group: Literal["all", "warehouse", "product", "category", "region"] = "all"
    wh: str | None = Field(None, pattern="^[A-Z]{2}$")
    sku: str | None = Field(None, pattern=r"^SKU-\d{4}$")
    region: Literal["华东", "华南", "华北", "西南"] | None = None
    category: Literal["影音数码", "数码配件", "办公外设", "智能穿戴"] | None = None
    source: str | None = Field(None, pattern="^[A-Z]{2}$")
    requested: int | None = Field(None, gt=0, le=1000000)
    limit: int = Field(20, ge=1, le=80)


def functions():
    props = {k: {"type": "string", "enum": list(v)} for k, v in [("metric", METRICS), ("group", GROUPS)]}
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": props if name == "query" else {},
                    "required": list(props) if name == "query" else [],
                },
            },
        }
        for name, desc in ROUTES.items()
    ]


def messages(q):
    system = "选择一个库存工具。指标 " + "，".join(k + "=" + v[0] for k, v in METRICS.items())
    system += (
        "。group 指分组字段，指定单仓不代表按仓分组，默认 all。"
        "要求调货、补货方案或调拨建议用 transfer，审批后才执行。"
        "只询问能否补足或外采缺口用 assess，一次核查所有仓库。"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": q}]


def canonical(metric, group):
    if metric not in METRICS or group not in GROUPS:
        raise ValueError("不支持的库存口径")
    key = "" if group == "all" else group + " AS bucket, "
    suffix = "" if group == "all" else " GROUP BY " + group
    return f"SELECT {key}SUM({metric}) AS value FROM inventory{suffix}"


def schema_context(q, metric, group):
    examples = [
        (f"{label}统计{v[0]}", canonical(k, g)) for k, v in METRICS.items() for g, label in GROUPS.items()
    ]
    order = lexical(q, [x[0] for x in examples])
    context = [examples[i] for i in order[:2]]
    return {
        "fields": [metric] + ([group] if group != "all" else []),
        "examples": context,
        "lineage": "sp.stock → inventory 每个仓库与 SKU 对应一行，范围已由后端绑定",
    }


def sql_messages(q, metric, group):
    # The planner resolved follow-ups and filters already. The SQL model only
    # sees the aggregation it must produce over the server-scoped relation.
    fields = schema_context(q, metric, group)["fields"]
    aggregation = (
        "返回一行一列合计，不要分组，不要 bucket 列。"
        if group == "all"
        else f"按 {group} 列 GROUP BY，第一列为 {group} AS bucket。"
    )
    system = (
        "只输出一条 PostgreSQL SELECT。表 inventory 已限定范围，"
        f"可用字段为 {', '.join(fields)}。不要 WHERE、排序、JOIN、LIMIT。"
        f"{aggregation}指标列 {metric} 用 SUM 聚合，别名为 value。"
    )
    intent = f"{GROUPS[group]}统计{METRICS[metric][0]}"
    return [{"role": "system", "content": system}, {"role": "user", "content": intent}]


def guard(sql, plan):
    trees = sqlglot.parse(sql, read="postgres") if len(sql) < 1500 else []
    expected = canonical(plan.metric, plan.group)
    if len(trees) == 1 and isinstance(trees[0], exp.Select):
        node = trees[0]
        if node.args.get("where") is not None:
            raise ValueError(
                "发现重复范围过滤。inventory 已由服务端按参数筛选，必须删除整个 WHERE 子句。"
                "请保留聚合函数，分组要求为 " + plan.group + "（all 表示无分组）。"
            )
    if (
        len(trees) != 1
        or not isinstance(trees[0], exp.Select)
        or trees[0] != sqlglot.parse_one(expected, read="postgres")
    ):
        raise ValueError("只允许 inventory 上指定的 SUM 指标和分组，检查字段、别名及查询权限")
    return expected


def execute(sql, plan):
    allowed = guard(sql, plan)
    conditions = []
    args = []
    for field in ["sku", "wh", "region", "category"]:
        if value := getattr(plan, field):
            conditions.append(field + "=%s")
            args.append(value)
    scope = " AND ".join(conditions) or "TRUE"
    stmt = f"WITH inventory AS (SELECT * FROM sp.stock WHERE {scope}) " + allowed
    with connect() as c:
        c.execute("SET TRANSACTION READ ONLY")
        c.execute("SET LOCAL ROLE stockpilot_reader")
        c.execute("SET LOCAL statement_timeout='3s'")
        c.execute("SET LOCAL search_path=pg_catalog")
        cost = c.execute("EXPLAIN (FORMAT JSON) " + stmt, args).fetchone()["QUERY PLAN"][0]["Plan"][
            "Total Cost"
        ]
        if cost > 1000000:
            raise ValueError("预计查询成本超限")
        rows = c.execute(stmt, args).fetchall()
    rows.sort(key=lambda x: -(x["value"] or 0))
    return {"rows": rows[: plan.limit], "sql": stmt, "params": args, "count": len(rows)}


def query(question, plan):
    history = []
    result = None
    source = "指标模板"
    if os.getenv("LLM_URL"):
        msgs = sql_messages(question, plan.metric, plan.group)
        for _ in range(3):
            sql = ""
            try:
                sql = complete(msgs)
                result = execute(sql, plan)
                source = os.getenv("LLM_MODEL", "stockpilot")
                break
            except (
                ValueError,
                TypeError,
                KeyError,
                sqlglot.errors.SqlglotError,
                psycopg.Error,
                httpx.HTTPError,
            ) as exc:
                why = str(exc)[:180] if isinstance(exc, ValueError) else type(exc).__name__
                history.append({"sql": sql, "error": why})
                if isinstance(exc, httpx.HTTPError):
                    break
                msgs += [
                    {"role": "assistant", "content": sql},
                    {"role": "user", "content": "请修正后重写 SQL。" + why},
                ]
    if result is None:
        result = execute(canonical(plan.metric, plan.group), plan)
    return dict(
        **result, source=source, repairs=history, metadata=schema_context(question, plan.metric, plan.group)
    )
