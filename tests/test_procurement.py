import asyncio

import pytest

from stockpilot import agents, db, graph, operations, planning
from stockpilot.query import Plan


def test_precheck_is_read_only(client, monkeypatch):
    def no_specialists(*args, **kwargs):
        pytest.fail("采购前核查不应启动其他模型角色")

    monkeypatch.setattr(agents, "choose", no_specialists)
    before = db.inventory()
    task = client.post("/api/ask", json={"question": "杭州仓 SKU-1001 需要外采多少？"}).json()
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


@pytest.mark.parametrize("strategy", ["single", "multi"])
def test_real_shortage_after_inbound_and_buffers(client, strategy):
    with db.connect() as c:
        c.execute("UPDATE sp.inventory SET incoming=20 WHERE wh='HZ' AND sku='SKU-1001'")
        c.execute("UPDATE sp.inventory SET on_hand=reserved+130 WHERE wh IN ('BJ','SH') AND sku='SKU-1001'")
    task = asyncio.run(graph.run(question="杭州仓无线蓝牙耳机采购前核查", strategy=strategy))
    a = task["result"]["assessment"]
    assert (a["incoming"], a["shortage"], a["covered"], a["uncovered"]) == (20, 82, 50, 32)
    assert (a["first_source"], a["first_qty"]) == ("GZ", 50)
    assert not db.transfers()


def test_strategy_survives_resume_and_request_is_scoped(client):
    task = asyncio.run(graph.run(question="采购前核查杭州仓", strategy="multi"))
    assert task["status"] == "clarify"
    reply = client.post(
        f"/api/tasks/{task['id']}/clarify", json={"text": "从广州仓调拨 SKU-1001 70件"}
    ).json()
    r = reply["result"]
    assert r["strategy"] == "multi" and reply["status"] == "done"
    assert (r["assessment"]["need"], r["assessment"]["uncovered"]) == (70, 20)
    assert "proposal" not in r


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
