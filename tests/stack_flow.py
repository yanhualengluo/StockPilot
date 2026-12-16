"""Opt-in local integration test, including an application and MCP worker restart."""

import json
import os
import sqlite3
import time
from pathlib import Path

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi.testclient import TestClient

from evals.transfer import audit
from scripts.check_observability import check
from stockpilot import db
from stockpilot.api import app


def review(result):
    evidence = {
        "建议": result["answer"],
        "库存和限制": result["proposal"],
        "现行条款": [x["text"] for x in result["rules"]["hits"]],
    }
    body = {
        "model": "reviewer",
        "temperature": 0,
        "max_tokens": 280,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": "你是仓储复核员。检查建议数量不超过调出能力、目的仓缺口和制度上限。核算调入后剩余缺口。仅输出 JSON，字段为 score (符合为1，否则为0) 和 reason (中文简述数字依据)。",
            },
            {"role": "user", "content": json.dumps(evidence, ensure_ascii=False)},
        ],
    }
    r = httpx.post("http://127.0.0.1:18768/v1/chat/completions", json=body, trust_env=False, timeout=60)
    grade = json.loads(r.raise_for_status().json()["choices"][0]["message"]["content"])
    assert grade["score"] in (0, 1) and grade["reason"]
    return grade


def test_integrated_transfer(warehouse_service, monkeypatch, tmp_path):
    keys = dict(
        line.split("=", 1) for line in Path(".runtime/lf-client.env").read_text().splitlines() if line
    )
    cfg = {
        "LLM_URL": "http://127.0.0.1:18769/v1",
        "LLM_MODEL": "stockpilot",
        "MILVUS_URI": "http://127.0.0.1:19537",
        "MCP_SIDECAR": "1",
        "RETRIEVAL": "hybrid",
        "STOCKPILOT_LOG": str(Path(".runtime/logs/stockpilot.jsonl").resolve()),
        "LANGFUSE_BASE_URL": "http://127.0.0.1:13071",
        "LANGFUSE_PUBLIC_KEY": keys["LANGFUSE_PUBLIC_KEY"],
        "LANGFUSE_SECRET_KEY": keys["LANGFUSE_SECRET_KEY"],
        "ES_URL": "http://127.0.0.1:19257",
        "KIBANA_URL": "http://127.0.0.1:15657",
        "LOGSTASH_URL": "http://127.0.0.1:19657",
        "OIDC_ISSUER": "https://issuer.local",
        "OIDC_AUDIENCE": "stockpilot",
        "OIDC_PUBLIC_KEY_FILE": str(tmp_path / "pub.pem"),
    }
    for k, v in cfg.items():
        monkeypatch.setenv(k, v)
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    Path(cfg["OIDC_PUBLIC_KEY_FILE"]).write_bytes(
        private.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
    )

    def auth(role):
        token = jwt.encode(
            {
                "tenant": "demo",
                "sub": "local-" + role,
                "roles": [role],
                "iss": cfg["OIDC_ISSUER"],
                "aud": "stockpilot",
                "exp": int(time.time()) + 900,
            },
            private,
            algorithm="RS256",
        )
        return {"Authorization": "Bearer " + token}

    def ask(text, session=None):
        return (
            api.post("/api/ask", json={"question": text, "session": session}, headers=auth("analyst"))
            .raise_for_status()
            .json()
        )

    def approve(role):
        return (
            api.post(
                "/api/tasks/" + task["id"] + "/decision",
                json={"revision": 1, "approve": True},
                headers=auth(role),
            )
            .raise_for_status()
            .json()
        )

    with TestClient(app) as api:
        probes = api.get("/api/runtime", headers=auth("analyst")).raise_for_status().json()
        assert len(probes) == 9 and all(x["status"] == "ok" for x in probes), probes
        before = ask("按仓库统计可用库存")
        assert before["result"]["data"]["source"] == "stockpilot"
        follow = ask("那上海仓呢？", before["session"])
        assert follow["result"]["plan"]["wh"] == "SH" and follow["result"]["plan"]["metric"] == "available"
        old = ask("2025年调拨上限是多少")["result"]
        assert "60 件" in old["answer"] and old["rules"]["backend"] == "milvus-server"
        task = ask("为杭州仓 SKU-1001 生成调拨建议")
        initial = task["result"]
        assert initial["proposal"]["qty"] == 100 and initial["origin"].startswith("Qwen3")
        assert initial["rules"]["backend"] == "milvus-server" and initial["rules"]["followups"]
        assert approve("reviewer")["result"]["stage"] == 2 and not db.transfers()
        prev_token = os.environ["MCP_TOKEN"]
    with TestClient(app) as api:
        assert os.environ["MCP_TOKEN"] != prev_token
        done = approve("supervisor")
        code = done["result"]["order"]
        assert len(done["approvals"]) == 2
        status = ask(code + " 调拨状态")["result"]["data"]["transfers"]
        assert len(status) == 1 and status[0]["status"] == "in_transit"
        for _ in range(2):
            received = (
                api.post("/api/transfers/" + code + "/receive", headers=auth("receiver"))
                .raise_for_status()
                .json()
            )
            assert received["status"] == "received"
        for _ in range(70):
            time.sleep(0.25)
            with db.connect() as c:
                counts = c.execute("""SELECT (SELECT count(*) FROM sp.transfers) AS orders,
                            (SELECT count(*) FROM sp.notifications) AS notifications,
                            (SELECT count(*) FROM sp.wms_sync WHERE sent IS NOT NULL) AS acknowledged""").fetchone()
            if counts["notifications"] == counts["acknowledged"] == 2:
                break
        assert counts == {"orders": 1, "notifications": 2, "acknowledged": 2}
        balance = api.get("/api/wms/reconciliation", headers=auth("analyst")).raise_for_status().json()
        assert balance["rows"] == 80 and balance["mismatches"] == 0
        with sqlite3.connect(warehouse_service) as ledger:
            actual = dict(
                ledger.execute(
                    "SELECT wh,on_hand-reserved FROM inventory WHERE wh IN ('HZ','SH') AND sku='SKU-1001'"
                )
            )
            assert (
                actual == {"HZ": 118, "SH": 182}
                and ledger.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2
            )
        cache = db.cache()
        redis_state = {
            "session": bool(cache.exists("sp:session:" + before["session"])),
            "notices": cache.xlen("sp:notices"),
            "shortage": cache.zscore("sp:short", "HZ:SKU-1001"),
            "limited": bool(list(cache.scan_iter("sp:limit:*"))),
        }
        assert redis_state == {"session": True, "notices": 2, "shortage": 2, "limited": True}
    grade = review(initial)
    reconciliation = audit(initial["proposal"], grade)
    assert reconciliation["constraints_satisfied"]
    trace = check(initial["trace_id"])
    sql_trace = before["result"]["trace_id"]
    with httpx.Client(auth=(keys["LANGFUSE_PUBLIC_KEY"], keys["LANGFUSE_SECRET_KEY"]), trust_env=False) as h:
        obs = (
            h.get(cfg["LANGFUSE_BASE_URL"] + "/api/public/traces/" + sql_trace)
            .raise_for_status()
            .json()["observations"]
        )
        tool = next(o for o in obs if o["name"] == "inventory_query")
        assert tool["output"]["transport"] == "streamable-http"
        assert any(
            o["type"] == "GENERATION" and o["usage"]["total"] and o["parentObservationId"] == tool["id"]
            for o in obs
        )
    proof = {
        "services": probes,
        "task": task["id"],
        "order": code,
        "retrieval": initial["rules"]["backend"],
        "route": initial["origin"],
        "sql_trace_id": sql_trace,
        "mcp": tool["output"]["transport"],
        "checkpoint_restored": True,
        "approval_stages": [a["stage"] for a in done["approvals"]],
        "observations": trace,
        "warehouse": balance,
        "after_duplicate_receipt": counts,
        "available": actual,
        "redis": redis_state,
        "audit": reconciliation,
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/stack.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2) + "\n")
