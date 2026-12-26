import asyncio
import json

import httpx
import pytest

from evals import multi_agent
from stockpilot import db, graph, operations, planning
from stockpilot.query import Plan


@pytest.fixture
def model_requests(monkeypatch):
    calls = []

    def respond(self, request):
        assert str(request.url) == "http://model.test/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["parallel_tool_calls"] is False
        calls.append(payload["messages"][-1]["content"])
        tool = {"function": {"name": "transfer", "arguments": "{}"}}
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [tool]}}]})

    monkeypatch.setenv("LLM_URL", "http://model.test/v1")
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    return calls


def test_precheck_is_read_only(client, model_requests):
    before = db.inventory()
    task = client.post("/api/ask", json={"question": "杭州仓 SKU-1001 需要外采多少？"}).json()
    assert model_requests == ["杭州仓 SKU-1001 需要外采多少？"]
    result = task["result"]
    assert task["status"] == "done" and not result.get("proposal")
    check = result["assessment"]
    assert (check["covered"], check["uncovered"], check["first_qty"]) == (102, 0, 100)
    assert check["first_source"] == "SH"
    assert (
        client.post(f"/api/tasks/{task['id']}/decision", json={"approve": True, "revision": 1}).status_code
        == 409
    )
    with pytest.raises(ValueError, match="只有调拨申请"):
        operations.dispatch(task["id"], Plan(**result["plan"]), {}, 1, "reviewer")
    assert db.inventory() == before and not db.transfers()


@pytest.mark.parametrize("run_request", [graph.run, multi_agent.run], ids=["single", "offline"])
def test_real_shortage_after_inbound_and_buffers(client, run_request):
    with db.connect() as c:
        c.execute("UPDATE sp.inventory SET incoming=20 WHERE wh='HZ' AND sku='SKU-1001'")
        c.execute("UPDATE sp.inventory SET on_hand=reserved+130 WHERE wh IN ('BJ','SH') AND sku='SKU-1001'")
    task = asyncio.run(run_request(question="杭州仓无线蓝牙耳机采购前核查"))
    a = task["result"]["assessment"]
    assert (a["incoming"], a["shortage"], a["covered"], a["uncovered"]) == (20, 82, 50, 32)
    assert (a["first_source"], a["first_qty"]) == ("GZ", 50)
    assert not db.transfers()


def test_production_entry_points_reject_strategy(client):
    payload = {"question": "给杭州仓 SKU-1001 调拨", "strategy": "multi"}
    assert client.post("/api/ask", json=payload).status_code == 422
    with pytest.raises(TypeError, match="strategy"):
        asyncio.run(graph.run(**payload))


def test_clarify_keeps_preview_and_reuses_previous_model_call(client, model_requests):
    task = client.post("/api/ask", json={"question": "采购前核查杭州仓"}).json()
    assert task["status"] == "clarify"
    reply = client.post(
        f"/api/tasks/{task['id']}/clarify", json={"text": "从广州仓调拨 SKU-1001 70件"}
    ).json()
    r = reply["result"]
    assert model_requests == ["采购前核查杭州仓", "采购前核查杭州仓 从广州仓调拨 SKU-1001 70件"]
    assert r["strategy"] == "single" and reply["status"] == "done"
    assert (r["assessment"]["need"], r["assessment"]["uncovered"]) == (70, 20)
    assert "proposal" not in r


def test_replan_and_approval_do_not_repeat_model_call(client, model_requests):
    question = "给杭州仓 SKU-1001 调拨"
    task = client.post("/api/ask", json={"question": question}).json()
    assert task["status"] == "approval" and task["result"]["origin"] == "Qwen3 + 约束校验"
    assert task["result"]["proposal"]["qty"] == 100
    with db.connect() as c:
        c.execute("UPDATE sp.inventory SET incoming=98, version=version+1 WHERE wh='HZ' AND sku='SKU-1001'")
    url = f"/api/tasks/{task['id']}/decision"
    revised = client.post(url, json={"revision": 1, "approve": True}).json()
    assert revised["status"] == "approval" and not db.transfers()
    assert revised["result"]["proposal"]["qty"] == 4
    assert client.post(url, json={"revision": 2, "approve": True}).json()["status"] == "done"
    assert len(db.transfers()) == 1 and model_requests == [question]


def test_model_can_select_check_but_not_upgrade_to_approval(client, monkeypatch):
    monkeypatch.setenv("LLM_URL", "unused")
    monkeypatch.setattr(planning, "complete", lambda *_: {"route": "assess"})
    q = "杭州仓 SKU-1001，其他分部能支援吗？"
    assert planning.understand(q)[0].route == "assess"
    monkeypatch.setattr(planning, "complete", lambda *_: {"route": "transfer"})
    for question in (q, "杭州仓 SKU-1001 能否调货？不要申请。", "从广州仓给杭州仓调货 SKU-1001，先不建单"):
        assert planning.understand(question)[0].route == "assess"


def test_recheck_reads_new_stock(client):
    preview = client.post("/api/ask", json={"question": "杭州仓 SKU-1001 采购前核查"}).json()
    assert preview["result"]["assessment"]["first_qty"] == 100
    with db.connect() as c:
        c.execute("UPDATE sp.inventory SET incoming=98, version=version+1 WHERE wh='HZ' AND sku='SKU-1001'")
    fresh = client.post(
        "/api/ask",
        json={"question": "从上海仓向杭州仓申请调拨 SKU-1001 100件", "session": preview["session"]},
    ).json()
    assert fresh["status"] == "approval" and fresh["result"]["proposal"]["qty"] == 4
