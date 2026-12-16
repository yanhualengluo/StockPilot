"""Fresh query wording and changed inventory. No reuse as training or prompt examples."""

import asyncio
import hashlib
import json
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from run import HERE, concurrent, models, oracle, questions, rate


async def main():
    from stockpilot import db, graph

    db.init()
    seed = 517
    rng = random.Random(seed)
    with db.connect() as c:
        for r in db.inventory():
            locked = rng.randint(0, 45)
            c.execute(
                """UPDATE sp.inventory SET on_hand=%s,reserved=%s,incoming=%s,safety=%s,version=version+1
                        WHERE sku=%s AND wh=%s""",
                (
                    locked + rng.randint(1, 190),
                    locked,
                    rng.randint(1, 32),
                    rng.randint(52, 132),
                    r["sku"],
                    r["wh"],
                ),
            )
    snapshot = db.inventory()
    path = HERE / "shift.json"
    rows = json.loads(path.read_text())
    seen = {
        json.loads(line)["messages"][1]["content"]
        for line in Path(".runtime/train.jsonl").read_text().splitlines()
    }
    seen.update(v[0] for v in questions)
    assert not seen.intersection(x[0] for x in rows)
    assert os.environ.get("LLM_URL")
    report = {"seed": seed, "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "models": {}}

    async def process(item):
        q, m, g, f = item
        expected = oracle(snapshot, m, g, f)
        rec = {"question": q, "expected": expected, "ok": False}
        try:
            r = (await graph.run(question=q))["result"]
            data = r.get("data", {})
            got = {a.get("bucket", "all"): a["value"] for a in data.get("rows", [])}
            plan = r["plan"]
            rec.update(
                plan=plan,
                got=got,
                source=data.get("source"),
                ok=got == expected
                and plan["metric"] == m
                and plan["group"] == g
                and all(plan.get(k) == v for k, v in f.items()),
            )
        except Exception as exc:  # noqa: BLE001 - count all failed tasks
            rec["error"] = type(exc).__name__
        return rec

    for model in models:
        os.environ["LLM_MODEL"] = model
        data = await concurrent(rows, process)
        report["models"][model] = {"rate": rate([item["ok"] for item in data]), "records": data}
        print(model, report["models"][model]["rate"], flush=True)
    (HERE.parent / "results").mkdir(exist_ok=True)
    (HERE.parent / "results/shift.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    for k in (
        "DATABASE_URL",
        "REDIS_URL",
        "MCP_URL",
        "LANGFUSE_PUBLIC_KEY",
        "WMS_URL",
        "MILVUS_URI",
        "OIDC_PUBLIC_KEY_FILE",
        "TENANT_ID",
    ):
        os.environ.pop(k, None)
    with TemporaryDirectory(prefix="sp-shift-") as home:
        os.environ.update(STOCKPILOT_HOME=home, BUSINESS_DATE="2026-06-01", RETRIEVAL="bm25")
        asyncio.run(main())
