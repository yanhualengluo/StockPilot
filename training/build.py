"""Domain templates, never production transcripts or benchmark scores."""

import json
import random

from stockpilot.db import HOME, PRODUCTS, WH, init
from stockpilot.query import GROUPS, METRICS, Plan, canonical, execute, functions, messages, sql_messages


def tool(q, route, **params):
    call = {"type": "function", "function": {"name": route, "arguments": params}}
    return {
        "messages": messages(q) + [{"role": "assistant", "content": "", "tool_calls": [call]}],
        "tools": functions(),
    }


def build():
    init()
    rows = []
    for k, (label, aliases) in METRICS.items():
        for group, phrase in GROUPS.items():
            sql = canonical(k, group)
            assert execute(sql, Plan(route="query", metric=k, group=group))["rows"]
            for term in (label, aliases.split("|")[0]):
                q = f"{phrase}统计{term}"
                rows.append(tool(q, "query", metric=k, group=group))
                rows.append({"messages": sql_messages(q, k, group) + [{"role": "assistant", "content": sql}]})
    for wh in WH.values():
        for sku in list(PRODUCTS)[:5]:
            rows.append(tool(f"给{wh}{sku}生成调拨建议", "transfer"))
            rows.append(tool(f"查{wh}{sku}的调拨单进度", "status"))
    for topic in ["单次调拨", "保留缓冲", "收货流程", "安全库存", "审批", "库存缺口"]:
        for q in ["{}有什么规定", "旧版{}的规则", "解释一下{}的制度要求"]:
            rows.append(tool(q.format(topic), "policy"))
    random.Random(64).shuffle(rows)
    (HOME / "train.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(len(rows), "template examples")


if __name__ == "__main__":
    build()
