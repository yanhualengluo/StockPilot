import asyncio
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
import sqlglot

from stockpilot import db, operations, planning, query, search

Q = "为杭州仓 SKU-1001 生成调拨建议"
YES = {"revision": 1, "approve": True}


def ask(c, q=Q, session=None, key=None):
    r = c.post(
        "/api/ask", json={"question": q, "session": session}, headers={"Idempotency-Key": key} if key else {}
    )
    assert r.status_code == 200, r.text
    return r.json()


def decide(c, j, action=YES, **kwargs):
    return c.post("/api/tasks/" + j["id"] + "/decision", json=action, **kwargs)


def totals():
    stock = db.inventory("SKU-1001")
    return sum(x["on_hand"] + x["incoming"] for x in stock), {x["wh"]: x for x in stock}


def test_query_context(client):
    first = ask(client, "杭州仓 SKU-1001 的缺口是多少")
    assert first["result"]["data"]["rows"] == [{"value": 102}]
    assert db.cache().get("sp:session:" + first["session"])
    db.cache().delete("sp:session:" + first["session"])
    second = ask(client, "那上海仓呢", session=first["session"])
    assert second["result"]["data"]["rows"] == [{"value": 0}]
    assert second["result"]["plan"]["sku"] == "SKU-1001"


def test_sql_generation_uses_resolved_scope():
    first = query.sql_messages("杭州仓 SKU-1001 的缺口是多少", "shortage", "all")
    followup = query.sql_messages("那上海仓呢？", "shortage", "all")
    assert first == followup
    assert "shortage" in first[0]["content"] and "GROUP BY" not in first[0]["content"]
    assert first[1]["content"] == "合计统计缺货量"
    grouped = query.sql_messages("所有仓分别统计在库", "on_hand", "warehouse")
    assert "warehouse" in grouped[0]["content"] and "GROUP BY" in grouped[0]["content"]
    assert "on_hand" in grouped[0]["content"]


def test_repair(client, monkeypatch):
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
    with pytest.raises((ValueError, sqlglot.errors.SqlglotError)):
        query.guard(sql, query.Plan(route="query"))


def test_reader(client):
    with db.connect() as c:
        c.execute("SET LOCAL ROLE stockpilot_reader")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute("SELECT * FROM sp.tasks")


def test_versions():
    old = search.retrieve("2025年单次调拨上限是多少")
    assert old["hits"][0]["limit"] == 60
    now = search.retrieve("2025年单次调拨上限是多少", True)
    assert now["hits"][0]["limit"] == 100
    assert search.retrieve("2020年单次调拨上限")["hits"] == []


def test_read_only_proposal_and_rejection(client):
    before = totals()
    task = ask(client)
    assert task["result"]["proposal"]["qty"] == 100
    assert totals() == before
    r = decide(client, task, dict(YES, approve=False))
    assert r.json()["status"] == "rejected"
    assert totals() == before and not db.transfers()
    assert decide(client, task).status_code == 409


def test_resume(client):
    t = ask(client, "我需要调拨建议")
    assert t["status"] == "clarify"
    r = client.post("/api/tasks/" + t["id"] + "/clarify", json={"text": "杭州仓 SKU-1001"})
    assert r.json()["status"] == "approval"
    assert r.json()["result"]["proposal"]["target"] == "HZ"


def test_permissions(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "work")
    monkeypatch.setenv("REVIEW_KEY", "review")
    assert client.get("/api/workspace").status_code == 401
    client.headers.update({"X-API-Key": "work"})
    t = ask(client)
    assert decide(client, t).status_code == 403
    assert decide(client, t, headers={"X-Review-Key": "review"}).status_code == 200


def test_double_submit(client):
    a = ask(client, key="batch101")
    b = ask(client, key="batch101")
    assert a == b
    assert (
        client.post(
            "/api/ask", json={"question": "各仓库存"}, headers={"Idempotency-Key": "batch101"}
        ).status_code
        == 409
    )


def test_concurrent_approval_and_receipt(client):
    count, before = totals()
    t = ask(client)
    with ThreadPoolExecutor(4) as pool:
        a = list(pool.map(lambda _: decide(client, t).json(), range(4)))
    assert len({x["result"]["order"] for x in a}) == 1 and len(db.transfers()) == 1
    assert totals()[0] == count
    assert totals()[1]["HZ"]["incoming"] == 100 and totals()[1]["HZ"]["on_hand"] == before["HZ"]["on_hand"]
    code = db.transfers()[0]["id"]
    with ThreadPoolExecutor(4) as pool:
        b = list(pool.map(lambda _: client.post(f"/api/transfers/{code}/receive").json(), range(4)))
    assert all(x["status"] == "received" for x in b)
    assert totals()[0] == count
    assert totals()[1]["HZ"]["available"] == 118 and totals()[1]["HZ"]["incoming"] == 0
    assert totals()[1]["SH"]["available"] == 182
    operations.publish()
    operations.publish()
    assert len(client.get("/api/workspace").json()["notices"]) == 2
    assert ask(client, f"{code} 的调拨状态")["result"]["data"]["transfers"][0]["status"] == "received"


def test_order_identifier_is_not_a_warehouse_filter(client, monkeypatch):
    from uuid import UUID

    monkeypatch.setattr(operations, "uuid4", lambda: UUID("12cd3456-7890-4000-8000-000000000000"))
    code = decide(client, ask(client)).json()["result"]["order"]
    assert code == "TR-12CD34567890"
    previous = ask(client, "成都仓 SKU-1002 的库存")
    result = ask(client, f"那 {code.lower()} 呢", session=previous["session"])["result"]
    assert result["plan"]["wh"] is None and result["plan"]["sku"] is None
    assert result["data"]["transfers"][0]["id"] == code
    for wh in ("杭州仓", "HZ", "SH"):
        assert ask(client, f"{wh} {code} 的调拨状态")["result"]["data"]["transfers"][0]["id"] == code
    assert not ask(client, f"CD {code} 的调拨状态")["result"]["data"]["transfers"]


def test_racing_distinct_orders(client):
    before = totals()[0]
    tasks = [ask(client), ask(client)]
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda t: decide(client, t).json(), tasks))
    assert sorted(t["status"] for t in results) == ["approval", "done"]
    other = next(t for t in results if t["status"] == "approval")
    assert other["result"]["revision"] == 2 and other["result"]["proposal"]["qty"] == 2
    assert decide(client, other).status_code == 409
    assert len(db.transfers()) == 1
    assert decide(client, other, dict(YES, revision=2)).json()["status"] == "done"
    assert totals()[1]["HZ"]["shortage"] == 0 and totals()[0] == before


def test_rollback(client, monkeypatch):
    t = ask(client)
    p = t["result"]
    before = totals()

    def fail(*args):
        raise RuntimeError("outbox write failed")

    monkeypatch.setattr(operations, "record", fail)
    with pytest.raises(RuntimeError):
        operations.dispatch(t["id"], query.Plan(**p["plan"]), p["proposal"], 1, "test")
    assert not db.transfers() and before == totals()


def test_rate_and_ranking(client):
    assert operations.top()[0] == "HZ:SKU-1001"
    assert [operations.permitted("a", 2) for _ in range(3)] == [True, True, False]


def test_capacity(client):
    assert ask(client, "从上海仓向杭州仓调拨 SKU-1001 30件")["result"]["proposal"]["qty"] == 30
    assert ask(client, "杭州仓向上海仓调拨 SKU-1001")["status"] == "blocked"


@pytest.mark.parametrize("q", ["南京仓库存", "SKU-9999 库存", "查询毛利", "今天的天气"])
def test_not_supported(q):
    with pytest.raises(ValueError):
        planning.understand(q)


def test_mcp(client):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def check():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "stockpilot.tools"],
            env=dict(os.environ, DATABASE_URL=db.dsn()),
        )
        async with stdio_client(params) as (rx, tx), ClientSession(rx, tx) as session:
            await session.initialize()
            tools = await session.list_tools()
            assert {t.name for t in tools.tools} == {
                "inventory_query",
                "policy_search",
                "stock_snapshot",
                "transfer_status",
            }
            result = await session.call_tool("stock_snapshot", {"sku": "SKU-1001"})
            assert result.structuredContent, str(result.content)[:500]
            assert len(result.structuredContent["stock"]) == 5
            bad = await session.call_tool("stock_snapshot", {"sku": "invalid"})
            assert bad.isError

    asyncio.run(check())


def test_region_category(client):
    r = ask(client, "按仓库统计华东数码配件可用库存")["result"]["data"]
    rows = db.inventory()
    assert r["params"] == ["华东", "数码配件"]
    assert sum(i["value"] for i in r["rows"]) == sum(
        i["available"] for i in rows if i["region"] == "华东" and i["category"] == "数码配件"
    )


def test_source_requires_target(client):
    t = ask(client, "从上海仓调出 SKU-1001")
    assert t["status"] == "clarify"
    r = client.post("/api/tasks/" + t["id"] + "/clarify", json={"text": "到杭州仓"})
    assert r.json()["result"]["proposal"]["source"] == "SH"


def test_stale_policy(client, monkeypatch):
    t = ask(client)
    monkeypatch.setenv("BUSINESS_DATE", "2025-07-01")
    reply = decide(client, t).json()
    assert reply["status"] == "approval"
    assert reply["result"]["proposal"]["qty"] == 60
    assert not db.transfers()


@pytest.mark.parametrize(
    ("field", "query"),
    [
        ("product", "智能眼镜的锁定库存"),
        ("category", "智能穿戴的可用量"),
        ("region", "华南还有多少可售"),
        ("warehouse", "成都仓在途有多少"),
    ],
)
def test_scalar_scope_is_not_implicit_grouping(monkeypatch, field, query):
    from stockpilot import planning

    monkeypatch.setenv("LLM_URL", "unused")
    monkeypatch.setattr(planning, "complete", lambda *_: {"route": "query", "group": field})
    plan, _ = planning.understand(query)
    assert plan.group == "all"


def test_specific_group_priority():
    from stockpilot import planning

    assert planning.understand("按商品类目列出可用量")[0].group == "category"
    assert planning.understand("华北地区按商品统计缺货量")[0].group == "product"
    assert planning.understand("全国各区域统计在库量")[0].group == "region"


def test_deadline_estimate_and_single_approval(client):
    before = totals()
    request = {"sku": "SKU-1001", "target": "HZ", "deadline": 24, "hours": {"SH": 30, "GZ": 12, "BJ": 24}}
    url = "/api/replenishment"
    result = client.post(url, json=request).json()
    assert (result["single_source"], result["single"]) == ("上海仓", 0)
    assert (result["gap"], result["allocated"], result["uncovered"]) == (102, 97, 5)
    assert {r["wh"]: r["qty"] for r in result["sources"]} == {"SH": 0, "BJ": 47, "GZ": 50, "CD": 0}
    result = client.post(url, json={**request, "deadline": 30}).json()
    assert (result["single"], result["allocated"], result["uncovered"]) == (100, 102, 0)
    assert [r["qty"] for r in result["sources"] if r["qty"]] == [100, 2]
    unknown = client.post(url, json={**request, "hours": {}}).json()
    assert unknown["allocated"] == 0 and unknown["uncovered"] == 102
    for invalid in [{"SH": -1}, {"GZ": False}, {"SH": 1.1}, {"XX": 1}]:
        assert client.post(url, json={**request, "hours": invalid}).status_code == 422
    assert before == totals() and client.get("/api/workspace").json()["tasks"] == []
    first = ask(
        client,
        "从广州仓调拨 SKU-1001 50 件到杭州仓（试算预计 12 小时，要求 2026/6/2 12:00:00 北京时间 前入库，审批时请复核时效）",
    )
    assert first["status"] == "approval"
    assert first["result"]["proposal"]["source"] == "GZ"
    assert decide(client, first).status_code == 200
    pending = client.post(url, json=request).json()
    assert pending["unverified"] == 50 and pending["shortage"] == 52 and pending["allocated"] == 47
    updated = client.post(url, json={**request, "hours": {**request["hours"], "HZ": 8}}).json()
    assert updated["inbound"] == 50 and updated["uncovered"] == 5


def test_replenishment_csv_is_read_only(client):
    before = totals()
    header = "\ufeff方向,SKU,仓库,区域,可用,安全库存,在途,到货小时\r\n"
    sheet = header + "调入,AX-01,北店,北区,4,80,6,48\r\n调出,AX-01,南店,南区,122,55,40,12\r\n"
    url = "/api/replenishment"
    result = client.post(url, json={"deadline": 12, "sheet": sheet}).json()
    assert result["sku"] == "AX-01" and result["target"] == "北店"
    assert (result["shortage"], result["gap"], result["unverified"]) == (70, 76, 6)
    assert result["sources"][0]["qty"] == 57 and result["uncovered"] == 19
    for bad in (
        sheet.replace("南店", "北店"),
        sheet.replace("调出", "调入"),
        sheet.replace("调入", "调出"),
        sheet.replace("南店", "=1+2"),
        sheet.replace("AX-01", "AX-02", 1),
        sheet.replace("122", "-1"),
        sheet.replace("可用", "在库"),
        sheet.replace("55", "0.5"),
        sheet.replace("122", "1e2"),
        sheet.replace(",48", ",-2"),
    ):
        assert client.post(url, json={"deadline": 12, "sheet": bad}).status_code == 422
    assert before == totals() and client.get("/api/workspace").json()["tasks"] == []


def test_rate_limit_refills_gradually(client):
    from stockpilot import db, operations

    def send():
        return operations.permitted("refill", 2, 60000)

    assert send() and send() and not send()
    # Simulate half a minute without slowing the test.
    db.cache().hincrby("sp:limit:v2:refill", "at", -30000)
    assert send() and not send()
