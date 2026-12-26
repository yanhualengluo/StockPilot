import asyncio
import os
import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from stockpilot import db, wms


def test_org_approval(client, tmp_path, monkeypatch):
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    path = tmp_path / "org.pem"
    path.write_bytes(private.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo))
    monkeypatch.setenv("OIDC_PUBLIC_KEY_FILE", str(path))
    monkeypatch.setenv("OIDC_ISSUER", "https://id.local")

    def headers(name, roles, org="demo", expiry=120):
        token = jwt.encode(
            {
                "sub": name,
                "roles": roles,
                "tenant": org,
                "iss": "https://id.local",
                "aud": "stockpilot",
                "exp": int(time.time()) + expiry,
            },
            private,
            algorithm="RS256",
        )
        return {"Authorization": "Bearer " + token}

    analyst = headers("requester", ["analyst", "reviewer"])
    reviewer = headers("checker", ["reviewer", "supervisor"])
    boss = headers("boss", ["supervisor"])
    receiver = headers("keeper", ["receiver"])
    assert client.get("/api/workspace", headers=headers("wrong", ["analyst"], "other")).status_code == 403
    assert (
        client.get("/api/workspace", headers=headers("expired", ["analyst"], expiry=-60)).status_code == 401
    )
    question = {"question": "给杭州仓 SKU-1001 调拨"}
    assert client.post("/api/ask", headers=boss, json=question).status_code == 403
    task = client.post("/api/ask", headers=analyst, json=question).json()

    def approve(who):
        return client.post(
            "/api/tasks/" + task["id"] + "/decision", headers=who, json={"revision": 1, "approve": True}
        )

    assert approve(analyst).status_code == 403
    assert approve(boss).status_code == 403
    assert approve(reviewer).json()["result"]["stage"] == 2
    assert approve(reviewer).json()["status"] == "approval"
    assert not db.transfers()
    completed = approve(boss).json()
    assert len(completed["approvals"]) == 2
    url = "/api/transfers/" + completed["result"]["order"] + "/receive"
    assert client.post(url, headers=boss).status_code == 403
    assert client.post(url, headers=receiver).json()["status"] == "received"


def test_tenant_rebinding(client, monkeypatch):
    monkeypatch.setenv("TENANT_ID", "other")
    with pytest.raises(RuntimeError, match="其他组织"):
        db.init()


def test_offline_comparison_matches_production_proposal(client):
    from evals import multi_agent

    question = "给杭州仓 SKU-1001 调拨"
    default = client.post("/api/ask", json={"question": question}).json()["result"]
    assert default["strategy"] == "single"
    assert not any("重新提交" in m["detail"] for m in default["steps"])
    result = asyncio.run(multi_agent.run(question=question))["result"]
    assert result["strategy"] == "multi" and result["proposal"] == default["proposal"]
    assert result["rules"]["followups"]
    assert {2, 3, 4} <= {hit["section"] for hit in result["rules"]["hits"]}
    assert any("重新提交" in m["detail"] for m in result["steps"])
    assert result["proposal"]["qty"] == 100


@pytest.mark.parametrize("question", ["给杭州仓 SKU-1001 调拨", "杭州仓 SKU-1001 采购前核查"])
def test_missing_evidence(client, monkeypatch, question):
    from stockpilot import agents

    original = agents.invoke

    async def missing(tool, **params):
        if tool == "policy_search":
            return {"hits": [], "recall": {}, "version": "2.0"}
        return await original(tool, **params)

    monkeypatch.setattr(agents, "invoke", missing)
    task = client.post("/api/ask", json={"question": question}).json()
    assert task["status"] == "blocked" and not db.transfers()
    assert not task["result"].get("assessment")


def test_warehouse_roundtrip(client, monkeypatch, warehouse_service):
    import sqlite3

    path = warehouse_service
    service_token = os.environ["WMS_TOKEN"]
    with sqlite3.connect(path) as ledger:
        ledger.execute("UPDATE inventory SET on_hand=on_hand+1 WHERE wh='SH' AND sku='SKU-1001'")
    assert client.get("/api/wms/reconciliation").json()["mismatches"] == 1
    assert client.post("/api/wms/import").json()["applied"] == 1
    assert not wms.reconcile()["mismatches"]
    monkeypatch.setenv("WMS_TOKEN", "wrong")
    task = client.post("/api/ask", json={"question": "给杭州仓 SKU-1001 调拨"}).json()
    r = client.post("/api/tasks/" + task["id"] + "/decision", json={"approve": True, "revision": 1}).json()
    code = r["result"]["order"]
    wms.push()
    with pytest.raises(ValueError, match="待确认"):
        wms.reconcile(True)
    monkeypatch.setenv("WMS_TOKEN", service_token)
    wms.push()
    assert not wms.reconcile()["mismatches"]
    client.post("/api/transfers/" + code + "/receive")
    wms.push()
    with db.connect() as c:
        c.execute("UPDATE sp.wms_sync SET sent=NULL")
    wms.push()
    assert not wms.reconcile()["mismatches"]
    with sqlite3.connect(path) as ledger:
        assert ledger.execute("select count(*) from events").fetchone()[0] == 2
        assert (
            ledger.execute(
                "select on_hand-reserved from inventory where wh='HZ' and sku='SKU-1001'"
            ).fetchone()[0]
            == 118
        )


def test_http_mcp_process(monkeypatch):
    import asyncio

    import httpx
    from fastapi.testclient import TestClient

    from stockpilot import tools
    from stockpilot.api import app

    monkeypatch.setenv("MCP_SIDECAR", "1")
    with TestClient(app) as api:
        url = os.environ["MCP_URL"]
        with httpx.Client(trust_env=False, timeout=3) as raw:
            assert raw.get(url).status_code == 401
            assert (
                raw.get(
                    url,
                    headers={"Authorization": "Bearer " + os.environ["MCP_TOKEN"], "X-Organization": "other"},
                ).status_code
                == 403
            )
        assert asyncio.run(tools.advertised_tools()) == sorted(tools.registry)
        for q, route in [
            ("按仓库统计库存", "query"),
            ("2025年调拨上限是多少", "policy"),
            ("调拨单状态", "status"),
            ("给杭州仓 SKU-1001 申请调拨", "transfer"),
        ]:
            resp = api.post("/api/ask", json={"question": q})
            assert resp.status_code == 200, resp.text
            assert resp.json()["result"]["plan"]["route"] == route
    assert not os.getenv("MCP_URL") and not os.getenv("MCP_TOKEN")


def test_runtime_degraded(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "local-check")
    monkeypatch.setenv("LLM_URL", "http://127.0.0.1:1/not-public")
    monkeypatch.setenv("LLM_API_KEY", "private-token")
    assert client.get("/api/runtime").status_code == 401
    response = client.get("/api/runtime", headers={"X-API-Key": "local-check"})
    assert "private-token" not in response.text and "not-public" not in response.text
    state = {p["name"]: p["status"] for p in response.json()}
    assert state["FastMCP"] == "ok" and state["推理服务"] == "error"


def test_sse_progress_and_idempotent_delivery(client):
    import json

    body = {"question": "给杭州仓 SKU-1001 生成调拨建议"}
    headers = {"Idempotency-Key": "sample-task-progress"}

    def send():
        stream = client.post("/api/ask/stream", json=body, headers=headers)
        assert stream.headers["content-type"].startswith("text/event-stream")
        return [json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith("data: ")]

    data = send()
    assert data[0]["id"] == data[-1]["id"] == headers["Idempotency-Key"]
    steps = {e["step"] for e in data[1:-1]}
    assert {"policy_search", "stock_snapshot", "investigate", "decide"} <= steps
    assert not any(step.endswith("_agent") for step in steps)
    assert data[-1]["status"] == "approval"
    assert len(send()) == 2 and not db.transfers()
    bad = client.post("/api/ask/stream", json={"question": "广州仓库存"}, headers=headers)
    assert "event: failure" in bad.text


def test_independent_quantity_checks():
    from evals.transfer import audit

    p = {
        "source_available": 212,
        "source_safety": 50,
        "buffer": 5,
        "target_safety": 100,
        "destination_available": 15,
        "incoming": 8,
        "limit": 25,
        "qty": 25,
        "source": "A",
        "target": "B",
        "capacity": 157,
        "shortage": 77,
    }
    valid = audit(p, {"score": 0})
    assert valid["remaining"] == 52 and valid["constraints_satisfied"] and valid["review_required"]
    invalid = audit(dict(p, qty=50), {"score": 1})
    assert invalid["review_required"] and not invalid["constraints_satisfied"]
    assert not audit(dict(p, qty=0), {"score": 0})["review_required"]
