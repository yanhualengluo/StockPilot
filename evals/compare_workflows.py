"""Paired read-only procurement checks and transfer requests, using real model and MCP calls."""

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import random
import statistics
import tempfile
import time
from pathlib import Path

import httpx

CASES = Path(__file__).with_name("branch_requests.json")
LOCATIONS = ("HZ", "SH", "GZ", "BJ", "CD")
ARMS = ("single", "multi")
SEED = 271828
# Fixed demo SOP v2.0. Gold never reads a model answer, database view or production ranker.
SAFETY, BUFFER, LIMIT = 120, 10, 100


def reference(
    question, route, number=None, target=None, available=None, incoming=0, source=None, requested=None
):
    if route == "clarify":
        return {"status": "clarify"}
    amounts = dict(zip(LOCATIONS, available, strict=True))
    gap = max(0, SAFETY - amounts[target] - incoming)
    demand = min(gap, requested or gap)
    capacities = {
        k: v - SAFETY - BUFFER
        for k, v in amounts.items()
        if k != target and (not source or k == source) and v > SAFETY + BUFFER
    }
    eligible = min(demand, sum(capacities.values()))
    first = min(demand, LIMIT, max(capacities.values(), default=0))
    choices = [k for k, v in capacities.items() if v >= first]
    if target in ("HZ", "SH"):
        nearby = [k for k in choices if k in ("HZ", "SH")]
        choices = nearby or choices
    winner = max(choices, key=lambda k: (capacities[k], k)) if first else None
    status = "done" if route == "assess" else ("approval" if first else "blocked")
    result = {
        "status": status,
        "route": route,
        "sku": f"SKU-{number}",
        "target": target,
        "source": source,
        "requested": requested,
    }
    if route == "assess":
        result["assessment"] = {
            "need": demand,
            "covered": eligible,
            "uncovered": demand - eligible,
            "shortage": gap,
            "incoming": incoming,
            "first_source": winner,
            "first_qty": first,
            "sku": result["sku"],
            "target": target,
            "policy": "2.0",
            "limit": LIMIT,
        }
    elif first:
        result["proposal"] = {
            "source": winner,
            "qty": first,
            "shortage": gap,
            "capacity": capacities[winner],
            "sku": result["sku"],
            "target": target,
            "incoming": incoming,
            "policy": "2.0",
            "limit": LIMIT,
            "buffer": BUFFER,
        }
    return result


def observe(job):
    r = job["result"]
    plan = r.get("plan", {})
    out = {"status": job["status"]}
    if job["status"] != "clarify":
        out.update(
            route=plan.get("route"),
            sku=plan.get("sku"),
            target=plan.get("wh"),
            source=plan.get("source"),
            requested=plan.get("requested"),
        )
    if r.get("proposal"):
        out["proposal"] = {
            key: r["proposal"].get(key)
            for key in (
                "source",
                "qty",
                "shortage",
                "capacity",
                "sku",
                "target",
                "incoming",
                "policy",
                "limit",
                "buffer",
            )
        }
    if r.get("assessment"):
        out["assessment"] = r["assessment"]
    return out


def load_snapshot(db, case):
    if case[1] == "clarify":
        return
    _, _, number, target, available, incoming, *_ = case
    with db.connect() as conn, conn.cursor() as cur:
        cur.executemany(
            "UPDATE sp.inventory SET on_hand=%s+reserved, safety=%s,incoming=%s,"
            "version=version+1 WHERE wh=%s AND sku=%s",
            [
                (qty, SAFETY, incoming if wh == target else 0, wh, f"SKU-{number}")
                for wh, qty in zip(LOCATIONS, available, strict=True)
            ],
        )


async def attempt(run_request, log, case, gold):
    log.write_text("")
    start = time.perf_counter()
    try:
        job = await run_request(question=case[0])
        elapsed = time.perf_counter() - start
        result = job["result"]
        observed = observe(job)
        refs = {h["section"] for h in result.get("rules", {}).get("hits", []) if h["version"] == "2.0"}
        evidence = case[1] == "clarify" or {2, 3, 4} <= refs
    except Exception as exc:  # noqa: BLE001 - failed tasks stay in the paired denominator
        elapsed = time.perf_counter() - start
        observed = {"error": type(exc).__name__}
        evidence = False
        result = {}
    events = [json.loads(line) for line in log.read_text().splitlines()]
    gens = [e for e in events if e.get("operation") == "qwen"]
    tools = [e["tool"] for e in events if e.get("operation") == "tool"]
    tokens = [e.get("usage", {}).get("total", 0) for e in gens]
    outputs = sum(e.get("usage", {}).get("output", 0) for e in gens)
    valid = bool(gens) and all(tokens) and all(e.get("model") == os.environ["LLM_MODEL"] for e in gens)
    budget = len(gens) <= 6 and outputs <= 1800 and len(tools) <= 6
    return {
        "ok": observed == gold and evidence and valid and budget,
        "observed": observed,
        "evidence": evidence,
        "valid_usage": valid,
        "budget_ok": budget,
        "latency_ms": round(1000 * elapsed, 2),
        "calls": len(gens),
        "tokens": sum(tokens),
        "output_tokens": outputs,
        "actions": [e.get("route") or e.get("error", "other") for e in gens],
        "model_errors": sum("error" in e for e in gens),
        "tools": tools,
        "origin": result.get("origin"),
    }


def summary(pairs):
    result = {}
    for arm in ARMS:
        rows = [p[arm] for p in pairs]
        ms = sorted(r["latency_ms"] for r in rows)
        result[arm] = {
            "passed": sum(r["ok"] for r in rows),
            "total": len(rows),
            "by_task": {
                kind: [
                    sum(p[arm]["ok"] for p in pairs if p["type"] == kind),
                    sum(p["type"] == kind for p in pairs),
                ]
                for kind in ("assess", "transfer", "clarify")
            },
            "p50_ms": round(statistics.median(ms), 2),
            "p95_ms": ms[math.ceil(0.95 * len(ms)) - 1],
            "mean_ms": round(statistics.mean(ms), 2),
            "mean_calls": statistics.mean(r["calls"] for r in rows),
            "mean_tokens": statistics.mean(r["tokens"] for r in rows),
            "mean_tools": statistics.mean(len(r["tools"]) for r in rows),
            "mean_output_tokens": statistics.mean(r["output_tokens"] for r in rows),
            "calls": sum(r["calls"] for r in rows),
            "tokens": sum(r["tokens"] for r in rows),
            "route_fallback": sum(r["origin"] == "模型异常，规则接管" for r in rows),
            "route_correction": sum(r["origin"] == "规则纠正模型" for r in rows),
            "generation_errors": sum(r["model_errors"] for r in rows),
            "invalid_usage": sum(not r["valid_usage"] for r in rows),
            "over_budget": sum(not r["budget_ok"] for r in rows),
            "unexpected_approval": sum(
                p[arm]["observed"].get("status") == "approval" and p["expected"]["status"] != "approval"
                for p in pairs
            ),
        }
    result["single_only"] = [p["id"] for p in pairs if p["single"]["ok"] and not p["multi"]["ok"]]
    result["multi_only"] = [p["id"] for p in pairs if p["multi"]["ok"] and not p["single"]["ok"]]
    result["both_failed"] = [p["id"] for p in pairs if not p["multi"]["ok"] and not p["single"]["ok"]]
    result["different_decisions"] = sum(p["single"]["observed"] != p["multi"]["observed"] for p in pairs)
    # Resample whole requests so the two readings always come from the same snapshot.
    rng = random.Random(SEED)
    differences = [p["multi"]["latency_ms"] - p["single"]["latency_ms"] for p in pairs]
    sampled = sorted(sum(rng.choices(differences, k=len(pairs))) / len(pairs) for _ in range(10000))
    result["single_faster"] = sum(d > 0 for d in differences)
    result["mean_ms_saved"] = round(statistics.mean(differences), 2)
    result["mean_ms_saved_ci95"] = [round(sampled[i], 2) for i in (249, 9749)]
    return result


def verify_report(path):
    report = json.loads(path.read_text())
    cases = json.loads(CASES.read_text())
    if hashlib.sha256(CASES.read_bytes()).hexdigest() != report["design"]["case_sha256"]:
        raise ValueError("题集哈希不匹配")
    pairs = report["pairs"]
    ids = list(range(1, len(cases) + 1))
    random.Random(SEED).shuffle(ids)
    if [p["id"] for p in pairs] != ids:
        raise ValueError("题号不全或顺序错误")
    for i, pair in enumerate(pairs):
        case = cases[pair["id"] - 1]
        gold = reference(*case)
        if (
            pair["type"] != case[1]
            or pair["expected"] != gold
            or tuple(pair["order"]) != (ARMS if i % 2 == 0 else ARMS[::-1])
        ):
            raise ValueError(f"对照配置错误，题号 {pair['id']}")
        for arm in ARMS:
            r = pair[arm]
            budget = r["calls"] <= 6 and r["output_tokens"] <= 1800 and len(r["tools"]) <= 6
            ok = r["observed"] == gold and r["evidence"] and r["valid_usage"] and budget
            if ok != r["ok"] or r["calls"] != len(r["actions"]) or budget != r["budget_ok"]:
                raise ValueError(f"评分记录不一致，题号 {pair['id']} {arm}")
    if report["summary"] != summary(pairs):
        raise ValueError("汇总数据与逐题结果不一致")
    print(f"已复算 {len(pairs)} 组结果")


async def run(folder, output):
    log = Path(folder) / "calls.jsonl"
    for k in (
        "DATABASE_URL",
        "REDIS_URL",
        "MCP_URL",
        "WMS_URL",
        "TENANT_ID",
        "OIDC_PUBLIC_KEY_FILE",
        "LANGFUSE_PUBLIC_KEY",
        "MILVUS_URI",
        "MCP_TOKEN",
    ):
        os.environ.pop(k, None)
    os.environ.update(
        STOCKPILOT_HOME=folder,
        BUSINESS_DATE="2026-06-01",
        RETRIEVAL="bm25",
        MCP_SIDECAR="1",
        STOCKPILOT_LOG=str(log),
    )
    os.environ.setdefault("LLM_MODEL", "stockpilot")
    model = os.environ["LLM_MODEL"]
    url = os.environ["LLM_URL"].rstrip("/")
    with httpx.Client(trust_env=False, timeout=10) as client:
        models = (
            client.get(
                url + "/models", headers={"Authorization": "Bearer " + os.getenv("LLM_API_KEY", "local")}
            )
            .raise_for_status()
            .json()
        )
        if model not in {m["id"] for m in models["data"]}:
            raise RuntimeError("指定模型未加载")
    from stockpilot import db, graph
    from stockpilot.mcp_service import sidecar

    if __package__:
        from . import multi_agent
    else:
        import multi_agent

    runners = {"single": graph.run, "multi": multi_agent.run}

    if db.HOME != Path(folder).resolve() or db.dsn.cache_info().currsize or db.cache.cache_info().currsize:
        raise RuntimeError("请在独立进程启动临时账本")
    db.init()
    indexed = list(enumerate(json.loads(CASES.read_text()), 1))
    random.Random(SEED).shuffle(indexed)
    pairs = []
    design = {
        "model": model,
        "case_sha256": hashlib.sha256(CASES.read_bytes()).hexdigest(),
        "seed": SEED,
        "retrieval": "bm25",
        "transport": "MCP streamable HTTP",
        "date": "2026-06-01",
        "temperature": 0,
        "parallel_tool_calls": False,
        "per_call_max_tokens": 300,
        "max_generations": 6,
        "max_tools": 6,
        "repetitions": 1,
        "comparison": "shared planner, data, policy and scorer; rule steps vs specialist model calls",
        "timing": "serial workflow through first response, two excluded warmups, alternating order",
    }
    async with sidecar():
        warm = ["请为成都仓 SKU-1001 生成调拨建议", "transfer", 1001, "CD", [18, 282, 180, 177, 92], 0]
        for arm in ARMS:
            row = await attempt(runners[arm], log, warm, reference(*warm))
            if not row["valid_usage"] or (arm == "multi" and row["calls"] < 3):
                raise RuntimeError(f"模型预热失败 {row}")
        for pos, (idx, case) in enumerate(indexed):
            load_snapshot(db, case)
            before = db.inventory()
            gold = reference(*case)
            order = ARMS if pos % 2 == 0 else ARMS[::-1]
            pair = {"id": idx, "type": case[1], "order": order, "expected": gold}
            for arm in order:
                pair[arm] = await attempt(runners[arm], log, case, gold)
                if db.inventory() != before or db.transfers():
                    raise RuntimeError(f"账本发生变化 {idx} {arm}")
            pairs.append(pair)
            print(
                f"{pos + 1}/{len(indexed)} case {idx}",
                *(f"{a}={pair[a]['ok']}/{pair[a]['calls']}" for a in ARMS),
                flush=True,
            )
    report = {"design": design, "summary": summary(pairs), "pairs": pairs}
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/workflows/run.json"))
    logging.basicConfig(level=logging.WARNING)
    parser.add_argument("--verify", type=Path, help="仅复算已保存的逐题记录和汇总")
    args = parser.parse_args()
    if args.verify:
        verify_report(args.verify)
    else:
        with tempfile.TemporaryDirectory(prefix="sp-pair-") as folder:
            asyncio.run(run(folder, args.output))
