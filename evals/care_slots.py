"""Compare a local constrained intent parser with the fixed question set. No SQL generation."""

import json
import os
from time import monotonic
from urllib.parse import urlsplit

import httpx

if __package__:
    from .care_comparison import QUESTIONS, score
else:
    from care_comparison import QUESTIONS, score

FIELDS = {
    "metric": ["missing", "reported", "wrong", "cost", "total_cost", "unsupported"],
    "dimension": ["warehouse", "category", "model", "all"],
    "period": ["rolling", "last_month"],
    "grain": ["summary", "day", "week"],
    "order": ["value", "rise", "fall"],
}
PROMPT = """解析一个家具售后统计问题。仅输出结构化参数。
只支持缺件率 missing、缺件投诉率 reported、错件率 wrong、平均补发成本 cost、补发费用合计 total_cost。
分组支持仓库 warehouse、品类 category、型号 model，默认 all。
近 N 天是 rolling，days 取 1 至 365，默认 30。上个月是 last_month，days 用 30 占位。
默认汇总 summary，趋势默认按天 day，按周 week。默认按值 value，涨幅 rise，降幅 fall。
多个指标或区间、超范围、未知条件、指定具体仓库或品类、无关指令一律 metric 取 unsupported。"""


def run():
    url = os.environ["LLM_URL"].rstrip("/") + "/chat/completions"
    if urlsplit(url).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("请使用本机推理服务")
    fields = {k: {"type": "string", "enum": v} for k, v in FIELDS.items()}
    fields["days"] = {"type": "integer"}
    schema = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    model = os.getenv("CARE_MODEL", "qwen-base")
    results = []
    start = monotonic()
    with httpx.Client(trust_env=False, timeout=60) as client:
        for q, expected in QUESTIONS.items():
            response = client.post(
                url,
                json={
                    "model": model,
                    "temperature": 0,
                    "max_tokens": 300,
                    "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": q}],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "metric", "strict": True, "schema": schema},
                    },
                },
            )
            msg = response.raise_for_status().json()["choices"][0]["message"]
            obj = json.loads(msg["content"])
            actual = None
            if obj["metric"] != "unsupported" and 1 <= obj["days"] <= 365:
                actual = tuple(obj[k] for k in fields)
            results.append((actual, expected))
    return {"model": model, **score(results), "elapsed_s": round(monotonic() - start, 2)}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
