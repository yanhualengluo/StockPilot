"""Replay Olist delivery intervals through the isolated FastAPI application and real local databases."""

import asyncio
import json
import logging
import os
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import httpx

from stockpilot.care.history import timelines

TODAY = date(2026, 6, 1)


def percentile(values, p):
    return round(sorted(values)[int((len(values) - 1) * p)] * 1000, 2) if values else None


def intake(rows):
    products = {}
    lines = []
    tasks = []
    for i, x in enumerate(rows):
        model = "M" + x.product[:15]
        r = random.Random(x.order + "-" + x.item)
        late = (x.delivered - x.expected).days > 0
        age = 0 if late else r.choice([2, 5, 12, 35])
        short = int(x.product[:8], 16) % 11 == 0
        code = "P" + x.product[:15]
        ref = "L" + str(i)
        if model not in products:
            products[model] = {
                "model": model,
                "edition": "sim",
                "name": "家具",
                "category": x.category,
                "parts": [
                    {
                        "code": "A" + x.product[:15],
                        "name": "侧板",
                        "pieces": 1,
                        "instruction": "第1箱底板",
                        "box": "A",
                    },
                    {
                        "code": code,
                        "name": "连接扣",
                        "aliases": ["连接扣"],
                        "pieces": 4,
                        "instruction": "第2箱五金袋",
                        "box": "B",
                        "initial_stock": [
                            {
                                "warehouse": "S1",
                                "available": 0 if short else 5000,
                                "unit_fen": 300,
                                "freight_fen": 600,
                            }
                        ],
                    },
                ],
            }
        delivered = TODAY - timedelta(days=age)
        lines.append(
            {
                "ref": ref,
                "order_no": x.order,
                "model": model,
                "edition": "sim",
                "warehouse": "S1",
                "units": 1,
                "parcels": [
                    {"box": "A", "tracking": ref + "A", "delivered": str(delivered - timedelta(days=1))},
                    {"box": "B", "tracking": ref + "B", "delivered": None if late else str(delivered)},
                ],
            }
        )
        tasks.append(
            (ref, code, late, age, short, r.choice([1, 2]), r.choice(["missing", "missing", "wrong"]))
        )
    return list(products.values()), lines, tasks


def bedroom_intake(rows):
    # One synthetic wardrobe per bedroom order. Only the category, order and delay are historical.
    if __package__:
        from .care_language import PREFIXES, SUFFIXES, UTTERANCES
    else:
        from care_language import PREFIXES, SUFFIXES, UTTERANCES

    from stockpilot.care.fixtures import example_products

    product = example_products()[0]
    prompts = [(code, text) for code, values in UTTERANCES.items() for text in values]
    random.Random(204).shuffle(prompts)
    tasks, lines, problems = [], [], []
    for i, row in enumerate(rows):
        ref = f"L{i}"
        late = row.delivered > row.expected
        expected, text = prompts[i % len(prompts)]
        r = random.Random(row.order)
        problems.append((r.choice(PREFIXES) + text + r.choice(SUFFIXES), expected))
        # A simulated customer identifies the actual part independently of any model prediction.
        confirmed = expected or r.choice(["P201", "P202"])
        tasks.append((ref, confirmed, late, 0, False, 1, "missing"))
        lines.append(
            {
                "ref": ref,
                "order_no": row.order,
                "model": "WD-01",
                "edition": "V2",
                "warehouse": "杭州仓",
                "units": 1,
                "parcels": [
                    {"box": "A", "tracking": ref + "A", "delivered": str(TODAY - timedelta(days=1))},
                    {"box": "B", "tracking": ref + "B", "delivered": None if late else str(TODAY)},
                ],
            }
        )
    return [product], lines, tasks, problems


async def run(app, db, rows, concurrency, bedroom=False):
    if bedroom:
        products, lines, tasks, problems = bedroom_intake(rows)
    else:
        products, lines, tasks = intake(rows)
    request_times = defaultdict(list)
    durations = []
    counts = Counter()
    expected_orders = {}
    errors = []
    queue = asyncio.Queue()
    for i, t in enumerate(tasks):
        queue.put_nowait((i, t))

    def client(person):
        # Distinct simulated visitors in an in-process ASGI harness. No connection to a live server.
        transport = httpx.ASGITransport(app=app, client=(f"customer-{person}.invalid", 8080))
        return httpx.AsyncClient(transport=transport, base_url="http://test.invalid/api/care/", timeout=30)

    async def post(api, path, payload, key=None, expected=200):
        start = time.monotonic()
        reply = await api.post(path, json=payload, headers={"Idempotency-Key": key} if key else {})
        request_times[path.split("/")[-1]].append(time.monotonic() - start)
        if reply.status_code != expected:
            raise AssertionError(f"{path}: {reply.status_code} {reply.text[:90]}")
        return reply.json()

    async def batch(records, name):
        for offset in range(0, len(records), 100):
            async with client(name + str(offset)) as api:
                await post(api, "intake", {name: records[offset : offset + 100]})

    async with client("admin") as api:
        await post(api, "intake", {"policies": [{"version": "SIM", "days": 30, "starts": "2020-01-01"}]})
    await batch(products, "products")
    await batch(lines, "lines")
    request_times.clear()
    print("staged", len(tasks), len(products), flush=True)

    async def replay(api, i, t):
        ref, code, late, age, short, qty, issue = t
        key = "C" + str(i)
        data = {
            "ref": ref,
            "issue": issue,
            "problem": f"连接扣{'缺少' if issue == 'missing' else '错发'}{qty}个",
        }
        body = {"code": code, "claimed": qty, "revision": 1}
        url = "cases/" + key + "/"
        if bedroom:
            data["problem"], expected = problems[i]
        ticket = await post(api, "cases", data, key)
        assert ticket["status"] == "clarify" and not ticket["replacement"] and not ticket["code"]
        suggestion = ticket["suggestion"]
        if bedroom:
            if suggestion["method"].startswith("模型"):
                counts["model_attempts"] += 1
            if suggestion["method"].startswith("模型不可用"):
                counts["fallback"] += 1
            elif expected is None:
                counts["guessed" if suggestion["code"] else "abstained"] += 1
            else:
                counts["matched" if suggestion["code"] == expected else "unmatched"] += 1
            counts["pending_human_confirmation"] += 1
        else:
            assert suggestion["code"] == code
        if i % 13 == 0:
            assert (await post(api, "cases", data, key))["id"] == key
            counts["idempotent_retry"] += 1
        if i % 23 == 0:
            await post(api, url + "confirm", dict(body, code="NOT_IN_BOM"), expected=422)
            counts["blocked_invalid_component"] += 1
        t = await post(api, url + "confirm", body)
        if late:
            assert t["status"] == "waiting" and not t["replacement"]
            counts["held_in_transit"] += 1
            event = {
                "event": key + "D",
                "kind": "parcel_delivered",
                "tracking": ref + "B",
                "ref": ref,
                "box": "B",
                "occurred": str(TODAY),
            }
            assert (await post(api, "logistics", event))["applied"]
            if i % 2 == 0:
                closed = await post(api, url + "close", {"revision": 2})
                assert closed["status"] == "closed" and not closed["replacement"]
                counts["found_in_last_box"] += 1
                return
            t = await post(api, url + "confirm", dict(body, revision=2))
        if short or age > 30:
            assert t["status"] == "manual" and not t["replacement"]
            counts["manual_expired" if age > 30 else "manual_supply"] += 1
            return
        assert t["status"] == "review" and t["proposal"]["qty"] == qty
        approve = i % 19 != 0
        for _ in range(6):
            t = await post(api, url + "decision", {"revision": t["revision"], "approve": approve})
            if t["status"] != "review":
                break
            counts["version_recheck"] += 1
        if not approve:
            assert t["status"] == "rejected" and not t["replacement"]
            counts["rejected"] += 1
            return
        assert t["status"] == "allocated" and t["replacement"]["qty"] == qty, (key, t["status"], t["reason"])
        expected_orders[key] = (code, qty)
        if i % 7 == 0:
            alt = key + "X"
            await post(api, "cases", dict(data, problem=code) if bedroom else data, alt)
            duplicate = await post(api, "cases/" + alt + "/confirm", body)
            assert duplicate["status"] == "covered" and not duplicate["replacement"]
            counts["duplicate_blocked"] += 1
        for kind in ("dispatched", "received"):
            event = {
                "event": key + kind,
                "kind": kind,
                "ticket": key,
                "tracking": "SF" + key,
                "occurred": str(TODAY),
            }
            assert (await post(api, "logistics", event))["applied"]
            if i % 11 == 0:
                assert not (await post(api, "logistics", event))["applied"]
                counts["event_retries"] += 1
        counts["delivered_" + issue] += 1

    async def worker():
        while not queue.empty():
            i, task = queue.get_nowait()
            start = time.monotonic()
            try:
                async with client(i) as api:
                    await replay(api, i, task)
                counts["passed"] += 1
            except Exception as exc:  # noqa: BLE001 - preserve individual failure counts
                counts["failed"] += 1
                if len(errors) < 12:
                    errors.append([i, type(exc).__name__, str(exc)[:125]])
            durations.append(time.monotonic() - start)
            if len(durations) % 1000 == 0:
                print("finished", len(durations), "errors", counts["failed"], flush=True)

    start = time.monotonic()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    elapsed = time.monotonic() - start
    with db.connect() as c:
        actual = c.execute("""SELECT r.ticket,r.code,r.qty,c.status FROM care.replacements r
                 JOIN care.cases c ON r.ticket=c.id""").fetchall()
        mismatches = sum(
            expected_orders.get(r["ticket"]) != (r["code"], r["qty"]) or r["status"] != "received"
            for r in actual
        )
        missing = len(set(expected_orders) - {r["ticket"] for r in actual})
        initial = {
            (part["code"], stock["warehouse"]): stock["available"]
            for product in products
            for part in product["parts"]
            for stock in part.get("initial_stock", [])
        }
        for r in c.execute("SELECT code, warehouse, qty FROM care.replacements"):
            initial[r["code"], r["warehouse"]] -= r["qty"]
        final = {
            (s["code"], s["warehouse"]): s["available"]
            for s in c.execute("SELECT code,warehouse,available FROM care.stock")
        }
        stock_diff = sum(initial.get(k) != final.get(k) for k in initial.keys() | final.keys())
        extra = c.execute("""SELECT count(*) n FROM (SELECT t.ref,r.code FROM care.replacements r
                  JOIN care.cases t ON t.id=r.ticket GROUP BY 1,2 HAVING count(*)>1) d""").fetchone()["n"]
    latencies = [x for timings in request_times.values() for x in timings]
    result = {
        "mode": "in-process FastAPI, local PostgreSQL and Redis, no LLM or external calls",
        "real": "Olist furniture lines; signed later than promised triggers simulated parcel delay",
        "simulated": "BOM, cartons, claims, costs, approvals, stock, carrier events",
        "orders": len({x.order for x in rows}),
        "lines": len(rows),
        "models": len(products),
        "concurrency": concurrency,
        "requests": len(latencies),
        "counts": dict(counts),
        "replacements": len(actual),
        "order_mismatches": mismatches + missing,
        "duplicate_shipments": extra,
        "stock_mismatches": stock_diff,
        "elapsed_s": round(elapsed, 2),
        "cases_per_s": round(len(rows) / elapsed, 2),
        "case_ms": {"p50": percentile(durations, 0.5), "p95": percentile(durations, 0.95)},
        "api_ms": {"p50": percentile(latencies, 0.5), "p95": percentile(latencies, 0.95)},
        "errors": errors,
    }
    if bedroom:
        from stockpilot.care.retrieval import model_name

        result.update(
            mode="In-process FastAPI with local LLM, PostgreSQL and Redis",
            real="One line per delivered Olist bedroom order, delayed delivery triggers simulated B box delay",
            simulated="WD-01 V2 wardrobe, 20 core phrases, independent human confirmation, stock, approvals and carrier events",
            model=model_name(),
        )
    return result


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--data", default="olist-agent/data/raw")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument(
        "--bedroom-model", action="store_true", help="在卧室家具订单上使用本地模型和模拟人工核实"
    )
    args = parser.parse_args()
    if args.out.exists() or not 1 <= args.concurrency <= 32:
        raise ValueError("指定新输出文件，并发度 1 到 32")
    rows = list(timelines(args.data))
    url = os.getenv("LLM_URL", "")
    if args.bedroom_model:
        if urlsplit(url).hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("请指定本地 LLM_URL")
        rows = list({x.order: x for x in rows if x.category == "furniture_bedroom"}.values())
    rows = rows[: args.limit]
    if not rows or "stockpilot.db" in sys.modules or not __debug__:
        raise RuntimeError("请在独立进程中启用断言，并提供 Olist 数据")
    import atexit

    # pgserver owns the data directory until its shutdown hook at process exit.
    directory = TemporaryDirectory(prefix="care-db-")
    atexit.register(directory.cleanup)
    for k in (
        "DATABASE_URL",
        "CARE_OLIST_DIR",
        "REDIS_URL",
        "API_KEY",
        "REVIEW_KEY",
        "OIDC_PUBLIC_KEY_FILE",
        "WMS_URL",
        "MCP_URL",
        "LLM_URL",
        "LANGFUSE_PUBLIC_KEY",
        "STOCKPILOT_LOG",
        "TENANT_ID",
    ):
        os.environ.pop(k, None)
    os.environ.update(
        STOCKPILOT_HOME=directory.name, CARE_DEMO="0", MCP_SIDECAR="0", BUSINESS_DATE=TODAY.isoformat()
    )
    if args.bedroom_model:
        os.environ["LLM_URL"] = url
    from stockpilot import db
    from stockpilot.api import app

    logging.getLogger("httpx").setLevel(logging.WARNING)

    async def execute():
        async with app.router.lifespan_context(app):
            return await run(app, db, rows, args.concurrency, args.bedroom_model)

    out = asyncio.run(execute())
    db.cache().connection_pool.disconnect()
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(out)
    if args.bedroom_model and out["counts"].get("fallback", 0) == len(rows):
        raise RuntimeError("模型未返回有效结果")
    if any((out["errors"], out["order_mismatches"], out["duplicate_shipments"], out["stock_mismatches"])):
        sys.exit(1)


if __name__ == "__main__":
    main()
