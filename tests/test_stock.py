import os
from tempfile import TemporaryDirectory

import pytest
import sqlglot
from fastapi.testclient import TestClient

sandbox = TemporaryDirectory()
for key in ("DATABASE_URL", "REDIS_URL", "LLM_URL", "RETRIEVAL", "MILVUS_URI"):
    os.environ.pop(key, None)
os.environ["STOCKPILOT_HOME"] = sandbox.name
os.environ["BUSINESS_DATE"] = "2026-06-01"


@pytest.fixture
def client():
    from stockpilot.api import app

    with TestClient(app) as api:
        yield api


def test_workspace(client):
    data = client.get("/api/workspace").raise_for_status().json()
    assert len(data["stock"]) == len(data["warehouses"]) * 16 == 80
    assert data["rank"][0] == "HZ:SKU-1001"
    for row in data["stock"]:
        assert row["available"] == row["on_hand"] - row["reserved"]
        assert row["shortage"] == max(0, row["safety"] - row["available"] - row["incoming"])


def test_follow_up(client):
    def ask(q, session=None):
        return client.post("/api/ask", json={"question": q, "session": session}).raise_for_status().json()

    hz = ask("杭州仓 SKU-1001 的可用库存")
    sh = ask("那上海仓呢？", hz["session"])
    assert hz["result"]["data"]["rows"] == [{"value": 18}]
    assert sh["result"]["data"]["rows"] == [{"value": 282}]
    assert sh["result"]["plan"]["sku"] == "SKU-1001"


def test_repair(client, monkeypatch):
    from stockpilot import query

    monkeypatch.setenv("LLM_URL", "mock")
    responses = iter(["SELECT 9", query.canonical("shortage", "warehouse")])
    monkeypatch.setattr(query, "complete", lambda msgs: next(responses))
    r = query.query("各仓缺口", query.Plan(route="query", metric="shortage", group="warehouse"))
    assert len(r["repairs"]) == 1 and len(r["rows"]) == 5


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM inventory",
        "SELECT SUM(available) AS value FROM sp.inventory",
        "SELECT SUM(incoming) AS value FROM inventory",
        "SELECT SUM(available) AS value FROM inventory; SELECT 1",
        "SELECT SUM(available) AS value FROM inventory JOIN inventory b ON TRUE",
        "SELECT pg_sleep(1)",
    ],
)
def test_guard(sql):
    from stockpilot import query

    with pytest.raises((ValueError, sqlglot.errors.SqlglotError)):
        query.guard(sql, query.Plan(route="query"))


def test_versions():
    from stockpilot import search

    old = search.retrieve("2025年单次调拨上限是多少")
    assert old["hits"][0]["limit"] == 60
    now = search.retrieve("2025年单次调拨上限是多少", True)
    assert now["hits"][0]["limit"] == 100
    assert search.retrieve("2020年单次调拨上限")["hits"] == []


def test_policy_question(client):
    body = client.post("/api/ask", json={"question": "2025年单次调拨上限是多少"}).raise_for_status().json()
    assert "60 件" in body["result"]["answer"]
    assert body["result"]["rules"]["hits"][0]["version"] == "1.0"
