"""Measure actual requests to a local inference endpoint, independently of workflow throughput."""

import argparse
import json
import logging
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

from stockpilot.care.fixtures import example_products
from stockpilot.care.retrieval import match, model_name

# Vary wording around each meaning. These are controlled probes, not independent customer tickets.
UTTERANCES = {
    "P201": [
        "左手边宽柜里能挂长大衣的管子没给",
        "大格顶上那根九十厘米的圆管没有",
        "左侧用来吊长外套的金属管找不到",
        "最宽那边挂裙子的那根少了一件",
    ],
    "P202": [
        "右侧窄柜放衣架的圆管没送",
        "小格子上面四十五厘米那根没找到",
        "右手边挂短衣服的金属管似乎没装箱",
        "窄格顶上晾衬衣的那一截没有",
    ],
    "P203": [
        "开关柜门时能转动的金属片没送",
        "门板没法跟柜体连起来，开门时能转的那块小五金没有",
        "门内侧能开合的连接部件不见了",
        "左右门板里面那种可以活动的配件少了一块",
    ],
    "P204": [
        "五金袋里用于拧紧的带螺纹的小件少了两枚",
        "第2页五金包里要用工具旋紧的东西不够",
        "安装时要拧进去的带丝小金属件少了",
        "五金袋内要用起子拧紧的小件找不到了",
    ],
    None: [
        "挂衣服用的管子没给",
        "箱子里少了个东西",
        "金属管有一根找不着了，尺寸不清楚",
        "我需要补个配件，不知道名字",
    ],
}
PREFIXES = [
    "",
    "你好，",
    "刚拆快递，",
    "师傅说",
    "刚收到这套衣柜，",
    "售后您好，",
    "我对了下说明，",
    "安装到一半发现",
]
SUFFIXES = ["。", "，可以补寄吗？", "，怎么处理？", "，麻烦查下。"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    if opts.out.exists() or urlsplit(os.environ["LLM_URL"]).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("请指定新的输出文件和本机模型服务")
    cases = [
        (a + s + b, code)
        for code, values in UTTERANCES.items()
        for s in values
        for a in PREFIXES
        for b in SUFFIXES
    ]
    random.Random(201).shuffle(cases)
    docs = example_products()[0]["parts"]
    logging.getLogger("httpx").setLevel(logging.WARNING)

    def identify(case):
        text, expected = case
        start = monotonic()
        result = match(text, docs)
        method = result["method"]
        if method.startswith("模型不可用"):
            outcome = "invalid_response_or_fallback"
        elif expected is None:
            outcome = "guessed_when_unclear" if result["code"] else "correct_abstention"
        elif not result["code"]:
            outcome = "no_match"
        else:
            outcome = "correct" if result["code"] == expected else "incorrect"
        return outcome, monotonic() - start, expected is None, method

    start = monotonic()
    with ThreadPoolExecutor(max_workers=8) as workers:
        results = list(workers.map(identify, cases))
    latencies = sorted(t[1] for t in results)
    report = {
        "model": model_name(),
        "concurrency": 8,
        "elapsed_s": round(monotonic() - start, 2),
        "synthetic_core_phrases": sum(map(len, UTTERANCES.values())),
        "requests": len(results),
        "methods": dict(Counter(x[3] for x in results)),
        "model_attempts": sum(x[3].startswith("模型") for x in results),
        "clear": dict(Counter(x for x, _, unclear, _ in results if not unclear)),
        "ambiguous": dict(Counter(x for x, _, unclear, _ in results if unclear)),
        "ms": {str(p): round(latencies[int(len(latencies) * p / 100)] * 1000, 2) for p in (50, 95)},
    }
    opts.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
