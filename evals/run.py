"""Run from the repository root. Only synthetic data and local, explicitly specified model services."""

import asyncio
import hashlib
import json
import os
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import httpx

HERE = Path(__file__).resolve().parent
tasks_only = os.getenv("TASKS_ONLY") == "1"
dest = HERE.parent / "results" / ("replay" if tasks_only else "run")
models = ["qwen-base", "stockpilot"]
source = HERE / "holdout.json"
sha = hashlib.sha256(source.read_bytes()).hexdigest()
assert sha == (HERE / "holdout.sha256").read_text().split()[0]
corpus = json.loads(source.read_text())
questions = [(q, "query", m, g, filters) for q, m, g, filters in corpus["query"]]
questions += [(q, "policy", version, section, {}) for q, version, section in corpus["policy"]]
questions += [(q, route, None, None, {}) for q, route in corpus["actions"]]
assert len(questions) == len({x[0] for x in questions})


def save(name, payload):
    dest.mkdir(exist_ok=True, parents=True)
    tmp = dest / (name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(dest / (name + ".json"))


def oracle(rows, m, g, filters):
    total = {}
    for row in rows:
        if any(row[k] != v for k, v in filters.items()):
            continue
        dim = row[g] if g != "all" else "all"
        free = row["on_hand"] - row["reserved"]
        values = {
            "available": free,
            "shortage": max(0, row["safety"] - free - row["incoming"]),
            "surplus": max(0, free - row["safety"]),
        }
        total[dim] = total.get(dim, 0) + values.get(m, row[m])
    return total


def summary(times, elapsed):
    return {
        "n": len(times),
        "median_ms": round(median(times), 2),
        "p95_ms": round(sorted(times)[ceil(len(times) * 0.95) - 1], 2),
        "req_s": round(len(times) / elapsed, 3),
    }


def rate(a):
    return {"hits": sum(a), "n": len(a), "percent": round(100 * sum(a) / len(a), 2)}


async def concurrent(batch, fn, width=4):
    sem = asyncio.Semaphore(width)

    async def one(row):
        async with sem:
            return await fn(row)

    return await asyncio.gather(*(one(row) for row in batch))


async def run():
    from stockpilot import db, graph, policy, query, search
    from stockpilot.llm import complete

    db.init()
    inventory = db.inventory()
    train = Path(".runtime/train.jsonl")
    if train.exists():
        examples = {json.loads(line)["messages"][1]["content"] for line in train.read_text().splitlines()}
        assert not examples.intersection(r[0] for r in questions)
    else:
        raise ValueError("缺少训练集，无法检查问题交集")
    compare = {
        "heldout_sha256": sha,
        "train_sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
        "snapshot_rows": len(inventory),
        "model": {},
    }
    services = os.environ["LLM_URL"]
    async with httpx.AsyncClient(trust_env=False, timeout=70) as h:
        ids = {v["id"] for v in (await h.get(services + "/models")).json()["data"]}
        assert set(models) <= ids

    async def raw(item):
        q, route, metric, group, _scope = item
        a = {"route": route}
        if route == "query":
            a.update(metric=metric, group=group)
        try:
            x = await asyncio.to_thread(complete, query.messages(q), query.functions())
        except Exception as exc:  # noqa: BLE001 - record all failures in the denominator.
            x = {"error": type(exc).__name__}
        return {"q": q, "expected": a, "actual": x, "match": x == a}

    if tasks_only:
        os.environ["RETRIEVAL"] = "hybrid"
        compare["model"] = {m: {} for m in models}
    else:
        for model in models:
            os.environ["LLM_MODEL"] = model
            data = await concurrent(questions, raw)
            save("tool-" + model, data)
            compare["model"][model] = {
                "tool_exact": rate([v["match"] for v in data]),
                "query_arguments": rate([v["match"] for v in data if v["expected"]["route"] == "query"]),
            }
            print("tool", model, compare["model"][model], flush=True)
        # Independent gold label for retrieval is not exposed to the retriever.
        for mode in ("bm25", "hybrid"):
            os.environ["RETRIEVAL"] = mode
            records = []
            for q, edition, section in corpus["policy"]:
                hits = search.retrieve(q)["hits"]
                position = next(
                    (
                        idx
                        for idx, h in enumerate(hits, 1)
                        if (h["version"], h["section"]) == (edition, section)
                    ),
                    None,
                )
                records.append(
                    {"q": q, "gold": [edition, section], "rank": position, "hits": [h["id"] for h in hits]}
                )
            compare[mode] = {
                f"recall@{k}": rate([bool(r["rank"] and r["rank"] <= k) for r in records]) for k in (1, 3)
            }
            save("retrieval-" + mode, records)
            print(mode, compare[mode], flush=True)
    for model in models:
        os.environ["LLM_MODEL"] = model

        async def task(item):
            q, route, m, g, filters = item
            t0 = perf_counter()
            row = {"q": q, "route": route, "ok": False}
            try:
                task = await graph.run(question=q)
                r = task["result"]
                aid = r.get("plan", {}).get("route")
                row.update(
                    actual=aid, answer=r.get("answer"), planner=r.get("origin"), job_status=task["status"]
                )
                if route == "query":
                    expected = oracle(inventory, m, g, filters)
                    got = {a.get("bucket", "all"): a["value"] for a in r.get("data", {}).get("rows", [])}
                    row.update(
                        expected=expected,
                        got=got,
                        source=r.get("data", {}).get("source"),
                        sql=r.get("data", {}).get("sql"),
                        repairs=len(r.get("data", {}).get("repairs", [])),
                    )
                    row["ok"] = (
                        aid == route
                        and got == expected
                        and r["plan"]["metric"] == m
                        and r["plan"]["group"] == g
                        and all(r["plan"].get(k) == v for k, v in filters.items())
                    )
                elif route == "policy":
                    hits = r.get("rules", {}).get("hits", [])
                    row["expected"] = policy.clauses(
                        policy.edition("2025-02-01" if m == "1.0" else "2026-02-01")
                    )[g - 1]["text"]
                    row["ok"] = bool(
                        aid == route and hits and (hits[0]["version"], hits[0]["section"]) == (m, g)
                    )
                elif route == "transfer":
                    dest, sku, quantity = transfer_gold[q]
                    a = r.get("proposal", {})
                    row["expected"] = [dest, sku, quantity]
                    row["ok"] = (
                        aid == route
                        and task["status"] == "approval"
                        and (a.get("target"), a.get("sku"), a.get("qty")) == (dest, sku, quantity)
                        and a["source"] != dest
                    )
                else:
                    row["ok"] = aid == route and r["data"].get("transfers") == []
            except Exception as exc:  # noqa: BLE001 - record all failures in the denominator.
                row["error"] = type(exc).__name__
            row["ms"] = round(1000 * (perf_counter() - t0), 2)
            return row

        data = await concurrent(questions, task)
        save("tasks-" + model, data)
        sql = [r for r in data if r["route"] == "query"]
        compare["model"][model].update(
            task=rate([v["ok"] for v in data]),
            end_to_end_sql=rate([v["ok"] for v in sql]),
            sql_without_template_fallback=rate([v["ok"] and v.get("source") == model for v in sql]),
            template_fallbacks=sum(v.get("source") == "指标模板" for v in sql),
        )
        save("metrics", compare)
        print("tasks", model, compare["model"][model], flush=True)
    if tasks_only:
        return
    # Identical workload, interleaved models, two rounds, same warmed vLLM engine.
    perf = []
    async with httpx.AsyncClient(timeout=80, trust_env=False) as h:

        async def infer(item):
            start = perf_counter()
            response = await h.post(
                services + "/chat/completions",
                json={
                    "model": model,
                    "messages": query.messages(item[0]),
                    "tools": query.functions(),
                    "tool_choice": "auto",
                    "temperature": 0,
                    "max_tokens": 96,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            response.raise_for_status()
            result = response.json()
            return {
                "ms": round(1000 * (perf_counter() - start), 3),
                "tokens": result["usage"]["completion_tokens"],
                "tool": bool(result["choices"][0]["message"].get("tool_calls")),
            }

        for width in (1, 4):
            for round_id in range(2):
                for model in models if round_id == 0 else models[::-1]:
                    await infer(questions[-1])
                    start = perf_counter()
                    obs = await concurrent(questions[::3], infer, width)
                    elapsed = perf_counter() - start
                    perf.append(
                        {
                            "model": model,
                            "concurrency": width,
                            "round": round_id + 1,
                            "observations": obs,
                            "seconds": elapsed,
                        }
                    )
                    print("bench", model, width, round_id + 1, flush=True)
    save("inference", perf)
    for model in models:
        for width in (1, 4):
            group = [p for p in perf if p["model"] == model and p["concurrency"] == width]
            compare["model"][model][f"concurrency_{width}"] = summary(
                [o["ms"] for p in group for o in p["observations"]], sum(p["seconds"] for p in group)
            )
    save("metrics", compare)
    async with httpx.AsyncClient(timeout=75, trust_env=False) as h:

        async def judge(item):
            evidence = {k: item[k] for k in ("q", "expected", "answer")}
            resp = await h.post(
                os.environ["JUDGE_URL"] + "/chat/completions",
                json={
                    "model": "reviewer",
                    "messages": [
                        {
                            "role": "system",
                            "content": "你是独立仓储审阅员。仅以参考制度为准。回答与参考事实完全相符且回应问题记1，矛盾、张冠李戴或无依据记0。仅输出 JSON，键 score 为0或1，reason为简短理由。",
                        },
                        {"role": "user", "content": json.dumps(evidence, ensure_ascii=False)},
                    ],
                    "temperature": 0,
                    "max_tokens": 180,
                    "response_format": {"type": "json_object"},
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            resp.raise_for_status()
            grade = json.loads(resp.json()["choices"][0]["message"]["content"])
            if grade.get("score") not in (0, 1):
                raise ValueError("invalid judge output")
            return {**evidence, **grade}

        grades = await concurrent([v for v in data if v["route"] == "policy"], judge, 2)
        save("judge", grades)
        compare["judge"] = {"model": "Qwen3-8B-FP8", "policy_only": rate([x["score"] for x in grades])}
    save("metrics", compare)
    print(json.dumps(compare, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    transfer_gold = dict(
        zip(
            [q for q, t in corpus["actions"] if t == "transfer"],
            [("HZ", "SKU-1001", 25), ("BJ", "SKU-1015", 84), ("CD", "SKU-1013", 68), ("HZ", "SKU-1001", 100)],
            strict=True,
        )
    )
    tmp = TemporaryDirectory(prefix="stock-evaluation-")
    for k in [
        "DATABASE_URL",
        "REDIS_URL",
        "MCP_URL",
        "LANGFUSE_PUBLIC_KEY",
        "WMS_URL",
        "MILVUS_URI",
        "OIDC_PUBLIC_KEY_FILE",
        "TENANT_ID",
    ]:
        os.environ.pop(k, None)
    os.environ.update(STOCKPILOT_HOME=tmp.name, BUSINESS_DATE="2026-06-01")
    asyncio.run(run())
