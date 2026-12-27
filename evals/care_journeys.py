"""Small end-to-end checks on simulated orders. Use --model with a local LLM_URL."""

import argparse
import atexit
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import urlsplit

from fastapi.testclient import TestClient

BASE = "/api/care"
ORDER = "SO-1002-1"


def isolate(model):
    if model and urlsplit(os.getenv("LLM_URL", "")).hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("请指定本机 LLM_URL")
    if not model:
        os.environ.pop("LLM_URL", None)
    for key in (
        "REDIS_URL",
        "DATABASE_URL",
        "MILVUS_URI",
        "TENANT_ID",
        "CARE_OLIST_DIR",
        "OIDC_PUBLIC_KEY_FILE",
        "LANGFUSE_PUBLIC_KEY",
        "STOCKPILOT_LOG",
        "API_KEY",
        "REVIEW_KEY",
        "WMS_URL",
        "MCP_URL",
        "MCP_SIDECAR",
        "CARE_VISION_MODEL",
        "LLM_API_KEY",
    ):
        os.environ.pop(key, None)
    directory = TemporaryDirectory(prefix="care-journey-")
    atexit.register(directory.cleanup)
    os.environ.update(
        STOCKPILOT_HOME=directory.name,
        CARE_DEMO="1",
        BUSINESS_DATE="2026-06-01",
        CARE_RETRIEVAL="bm25",
        RETRIEVAL="bm25",
    )


def evaluate():
    from stockpilot import db
    from stockpilot.api import app
    from stockpilot.care import diagnosis, retrieval
    from stockpilot.care import investigation as inv

    def ledger():
        with db.connect() as c:
            return [
                c.execute(f"SELECT * FROM care.{name} ORDER BY 1,2").fetchall()
                for name in ("stock", "cases", "actions", "replacements")
            ]

    def request(path, body=None):
        response = client.get(BASE + path) if body is None else client.post(BASE + path, json=body)
        response.raise_for_status()
        return response.json()

    def chat(key, ref=ORDER):
        return f"/lines/{ref}/consult/{key}"

    def ask(url, turn, message):
        data = request(url, {"turn": turn, "message": message})
        if data["turn"] != turn + 1:
            raise ValueError("会话轮次不符")
        item = data["history"][-1]
        decisions.append(item)
        return item

    decisions, scores = [], {}
    with TestClient(app) as client:
        before = ledger()
        start = perf_counter()
        plan = {"plan": {"metric": "reported", "dimension": "warehouse"}}
        snapshot = inv.snapshot(inv.Request(**plan))
        result = request("/analysis/investigate", plan)
        decisions.append(result)
        tools = [step["tool"] for step in result["steps"]]
        replay = inv.examine(snapshot, replay=tools)
        comparable = ("overall", "focus", "rates", "lead", "stop", "tickets")
        lead = result.get("lead") or {}

        # Scope can narrow in either order. Compute the expected set from the underlying orders.
        def matches(scope):
            return len(
                {
                    row["order_no"]
                    for row in snapshot[3]
                    if row["current"]
                    and row["approved"]
                    and row["code"] == "P201"
                    and set(scope) <= {row["warehouse"], row["variant"]}
                }
            )

        matched = matches(result["focus"])
        residual = lead.get("overall_residual", {}).get("current")
        scores["investigation"] = (
            all(result[k] == replay[k] for k in comparable)
            and replay["usage"]["calls"] == 0
            and len(tools) <= inv.MAX_STEPS
            and "P201" in lead.get("label", "")
            and result["overall"]["current"]["n"] == 8
            and matches([]) == 4
            and matches(["杭州仓"]) == 3
            and lead["current"] == matched
            and lead["previous"] == 0
            and residual == {"n": 8 - matched, "d": 32, "value": round(100 * (8 - matched) / 32, 2)}
            and all(
                s["current"] == matches(s["scope"])
                for s in result["steps"]
                if s["tool"] == inv.PART and "P201" in s["label"]
            )
        )

        url = chat("edit", "SO-1001-1")
        initial = ask(url, 0, "缺少挂衣杆")
        aside = ask(url, 1, "包裹都签收了吗")
        right = ask(url, 2, "右侧的")
        left = ask(url, 3, "我说错了，是左侧的")
        scores["correction_after_interruption"] = (
            initial["status"] == "clarify"
            and aside["status"] == "logistics"
            and right.get("code") == "P202"
            and left.get("code") == "P201"
            and "右" not in left["query"]
            and left["intent"] == "correct"
        )
        split = ask(chat("split"), 0, "只收到A箱，挂衣杆没收到，可能漏发了吗？")
        question = ask(chat("split"), 1, "物流到哪了")
        pending = ask(chat("short"), 0, "缺少短杆")
        inbox = request("/followups")
        saved = len(inbox) == 2 and all(t["stage"] == "waiting" and t["boxes"] == ["B"] for t in inbox)
        unchanged = ledger() == before

    # Start a fresh application lifespan before the carrier callback.
    with TestClient(app) as client:
        recovered = request("/followups") == inbox
        event = {
            "event": "receipt",
            "kind": "parcel_delivered",
            "ref": ORDER,
            "box": "B",
            "tracking": "YT1002B",
            "occurred": "2026-06-01",
        }
        applied = request("/logistics", event)["applied"]
        duplicate = request("/logistics", event)["applied"]
        reviews = request("/followups")
        split_chat = request(chat("split"))
        short_chat = request(chat("short"))
        receipt, checked = (s["history"][-1] for s in (split_chat, short_chat))
        decisions.extend((receipt, checked))
        done = ask(chat("split"), split_chat["turn"], "已找到")
        remaining = request("/followups")
        scores["split_delivery_and_close"] = (
            split["status"] == "logistics"
            and question["intent"] == "aside"
            and saved
            and recovered
            and applied
            and not duplicate
            and len(reviews) == 2
            and all(t["stage"] == "review" for t in reviews)
            and split_chat["turn"] == 3
            and receipt["arrival"]
            and receipt["status"] == "clarify"
            and "packing" in receipt["evidence"]
            and not receipt.get("code")
            and done["status"] == "resolved"
            and [t["key"] for t in remaining] == ["short"]
        )
        confirmation = ask(chat("short"), short_chat["turn"], "仍然缺件")
        scores["recheck_before_candidate"] = (
            pending["status"] == "waiting"
            and "coverage" not in pending["evidence"]
            and short_chat["turn"] == 2
            and checked["arrival"]
            and checked["status"] == "clarify"
            and confirmation["status"] == "candidate"
            and confirmation.get("code") == "P202"
            and all(
                set(item["evidence"]) == {"part", "parcel", "coverage"} for item in (checked, confirmation)
            )
        )
        unchanged = unchanged and ledger() == before
        elapsed = round(1000 * (perf_counter() - start))

    counts = {
        k: sum(i["usage"].get(k, 0) for i in decisions)
        for k in ("calls", "prompt_tokens", "completion_tokens")
    }
    fallbacks = sum(i["mode"] == "fallback" for i in decisions)
    return {
        "dataset": "synthetic care demo, four development journeys, no customer traffic",
        "model": retrieval.model_name(),
        "business_date": "2026-06-01",
        "limits": {
            "reads_per_turn": diagnosis.MAX_READS,
            "calls_per_turn": diagnosis.MAX_CALLS,
            "investigation_steps": inv.MAX_STEPS,
        },
        "checks": scores,
        "ledger_unchanged": unchanged,
        "passed": all(scores.values())
        and unchanged
        and (not retrieval.model_name() or (counts["calls"] > 0 and not fallbacks)),
        "decisions": len(decisions),
        "tool_reads": sum(len(i["steps"]) for i in decisions),
        "fallback_decisions": fallbacks,
        "usage": counts,
        "elapsed_ms_including_app_restart": elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("请指定新输出文件")
    isolate(args.model)
    result = evaluate()
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    with args.out.open("x") as file:
        file.write(text + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
