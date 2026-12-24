"""Replay both decision policies on identical requests through the original StockPilot workflow."""

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path

from stockpilot.decision_agent import Recommendation, decide
from stockpilot.rl.continual import read_traces, save
from stockpilot.rl.environment import Environment, Task, encode
from stockpilot.rl.rewards import verify
from stockpilot.synthesis.export import digest


async def original(tasks, output):
    # Every write is confined to a new local database. Never approve or dispatch.
    if not os.getenv("LLM_URL"):
        raise ValueError("Set LLM_URL to the original StockPilot inference service before collecting traces")
    with tempfile.TemporaryDirectory(prefix="stockpilot-compare-") as home:
        for name in (
            "API_KEY",
            "OIDC_PUBLIC_KEY_FILE",
            "WMS_URL",
            "WMS_TOKEN",
            "MCP_URL",
            "DATABASE_URL",
            "REDIS_URL",
            "TENANT_ID",
            "LANGFUSE_PUBLIC_KEY",
            "ES_URL",
            "MILVUS_URI",
            "LOGSTASH_URL",
            "STOCKPILOT_LOG",
        ):
            os.environ.pop(name, None)
        os.environ.update(STOCKPILOT_HOME=home, RETRIEVAL="bm25", BUSINESS_DATE="2026-06-01")
        from stockpilot import db, graph, policy

        if db.HOME != Path(home):
            raise RuntimeError("A separate process with an isolated database is required")
        db.init()
        pending = Path(home) / "original.jsonl"
        with pending.open("x") as f:
            for task in tasks:
                if task.version > 2:
                    continue
                e = Environment(task)
                if (policy.edition()["limit"], policy.edition()["buffer"]) != (e.state.limit, e.state.buffer):
                    raise ValueError("Incompatible policy")
                with db.connect() as c:
                    for wh, s in e.state.stocks.items():
                        cursor = c.execute(
                            "UPDATE sp.inventory SET on_hand=%s,reserved=%s,safety=%s,incoming=%s,version=version+1 WHERE wh=%s AND sku=%s",
                            (s.on_hand, s.reserved, s.safety, s.incoming, wh, e.sku),
                        )
                        if cursor.rowcount != 1:
                            raise ValueError("Original inventory does not match the evaluation catalog")
                scope = f"{db.WH[e.target]} {e.sku}"
                if task.version == 1:
                    jobs = await asyncio.gather(
                        *[graph.run(question=f"查询{scope}的{m}") for m in ["可用库存", "缺货量"]]
                    )
                    a, b = [j["result"]["data"]["rows"][0]["value"] for j in jobs]
                    plan = {}
                    submitted = all(j["status"] == "done" for j in jobs)
                else:
                    job = await graph.run(question=f"为{scope}申请单仓调拨补足缺口，要求{e.deadline}天内到货")
                    jobs = [job]
                    p = job["result"].get("proposal", {})
                    a, b = p.get("destination_available"), p.get("shortage")
                    plan = {p["source"]: p["qty"]} if p.get("source") else {}
                    submitted = job["status"] == "approval" and p["target"] == e.target and p["sku"] == e.sku
                f.write(
                    encode(
                        {
                            "key": task.key,
                            "available": a,
                            "shortage": b,
                            "plan": plan,
                            "submitted": submitted,
                            "answers": [j["result"]["answer"] for j in jobs],
                            "origins": [j["result"]["origin"] for j in jobs],
                        }
                    )
                    + "\n"
                )
                f.flush()
        if db.transfers():
            raise RuntimeError("Unexpected live transfer")
        with output.open("x") as stream:
            stream.write(pending.read_text())


def common_success(task, rec):
    e = Environment(task)
    if not rec.submitted or (rec.available, rec.shortage) != (
        e.destination.available,
        e.destination.shortage,
    ):
        return False
    if task.version == 1:
        return not rec.allocations
    return len(rec.allocations) == 1 and all(
        q == rec.shortage and 0 < q <= e.capacity(w) for w, q in rec.allocations.items()
    )


def decision_roles(decision):
    if decision is None:
        return {}
    trial = json.loads(decision.read_text())
    roles = {}
    for path, selected, role in [
        (trial["parent"]["adapter"], not trial["accepted"], "parent"),
        (trial["adapter"], trial["accepted"], "candidate"),
    ]:
        sha = digest(Path(path) / "adapter_model.safetensors")
        roles[sha] = {"role": role, "selected": selected, "reason": trial["reason"]}
    if len(roles) != 2:
        raise ValueError("Decision must compare two distinct adapters")
    return roles


def benchmark(root, tasks, policies, decision=None):
    if (
        not policies
        or len(set(policies)) != len(policies)
        or any(not name.isidentifier() or name == "stockpilot" for name in policies)
    ):
        raise ValueError("Expected unique policy identifiers distinct from stockpilot")
    if (
        not tasks
        or len({t.key for t in tasks}) != len(tasks)
        or any(t.split != "eval" or t.spec for t in tasks)
    ):
        raise ValueError("Expected distinct held-out built-in cases")
    existing = {}
    for line in (root / "original.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["key"] in existing:
            raise ValueError("Duplicate request")
        existing[row["key"]] = Recommendation(
            row["available"], row["shortage"], row["plan"], row["submitted"]
        )
    if set(existing) != {t.key for t in tasks if t.version < 3}:
        raise ValueError("Original scenario set changed")
    scores = {"stockpilot": {t.key: common_success(t, existing[t.key]) for t in tasks if t.version < 3}}
    routed = {}
    protocol = digest(root / "protocol.json")
    roles = decision_roles(decision)
    labels = {}
    for name in policies:
        data = root / f"policy-{name}.jsonl"
        info = json.loads((root / f"policy-{name}.json").read_text())
        if info["protocol"] != protocol or info["traces"] != digest(data):
            raise ValueError("Unmatched inference protocol or modified trajectories")
        if (name == "base") != (info["adapter"] is None):
            raise ValueError("Only the baseline may use an unadapted model")
        if info["adapter"] in roles:
            labels[name] = roles[info["adapter"]]
        rows = read_traces(data)
        if [t.task for t in rows] != tasks:
            raise ValueError("Policy scenario set changed")
        by_key = {t.task.key: t for t in rows}
        scores[name] = {}
        routed[name] = []
        for t in tasks:
            rec, trace = decide(t, existing.get(t.key), lambda request, lookup=by_key: lookup[request.key])
            if trace:
                routed[name].append(t.key)
            scores[name][t.key] = common_success(t, rec) if t.version < 3 else verify(trace.replay()).success
    if len({tuple(keys) for keys in routed.values()}) != 1:
        raise ValueError("Unmatched routing")
    if roles and {x["role"] for x in labels.values()} != {"parent", "candidate"}:
        raise ValueError("Policies do not match the supplied decision")
    summary = {}
    for name, cases in scores.items():
        grouped = {}
        for v in range(1, 5):
            keys = [t.key for t in tasks if t.version == v and t.key in cases]
            if keys:
                grouped[v] = {"solved": sum(cases[k] for k in keys), "tasks": len(keys)}
        report = {"solved": sum(cases.values()), "tasks": len(cases), "skills": grouped}
        if name in labels:
            report["decision"] = labels[name]
        for other in summary:
            ref = scores[other]
            wins = sum(not ref[k] and cases[k] for k in ref)
            losses = sum(ref[k] and not cases[k] for k in ref)
            report["vs_" + other] = {
                "paired": len(ref),
                "before": sum(ref.values()),
                "after": sum(cases[k] for k in ref),
                "wins": wins,
                "losses": losses,
                "gain_pp": 100 * (wins - losses) / len(ref),
            }
        summary[name] = report
    save(root / "paired-outcomes.json", {"scores": scores, "routed": routed})
    save(root / "stockpilot-results.json", summary)
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policies", nargs="+", default=["base", "post"])
    parser.add_argument("--decision", type=Path, help="Attach the training decision using adapter hashes")
    args = parser.parse_args()
    tasks = [Task(**row) for row in json.loads((args.output / "tasks.json").read_text())]
    if not tasks or any(t.split != "eval" or t.spec for t in tasks):
        raise ValueError("Only held-out built-in cases can be replayed")
    target = args.output / "original.jsonl"
    if not target.exists():
        asyncio.run(original(tasks, target))
    benchmark(args.output, tasks, args.policies, args.decision)


if __name__ == "__main__":
    main()
