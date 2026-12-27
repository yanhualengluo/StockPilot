"""After-sales acceptance tests against the isolated PostgreSQL test cluster."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from stockpilot import db
from stockpilot.care import fixtures

BASE = "/api/care"
PARCEL_EVENT = {
    "kind": "parcel_delivered",
    "event": "E1",
    "ref": "SO-1002-1",
    "box": "B",
    "tracking": "YT1002B",
    "occurred": "2026-06-01",
}


@pytest.fixture
def care(client):
    with db.connect() as c:
        c.execute("TRUNCATE care.products,care.parts,care.policy CASCADE")
        fixtures.seed(c)
    return client


def new(c, key="issue", ref="SO-1001-1", problem="少了挂衣服的铁棍", issue="missing"):
    return c.post(
        BASE + "/cases",
        headers={"Idempotency-Key": key},
        json={"ref": ref, "problem": problem, "issue": issue},
    )


def act(c, key, path, revision, **fields):
    return c.post(f"{BASE}/cases/{key}/{path}", json={"revision": revision, **fields})


def confirm(c, key="issue", code="P201", qty=1, revision=1):
    return act(c, key, "confirm", revision, code=code, claimed=qty)


def query(c, q, previous=None):
    return c.post(BASE + "/analysis", json={"question": q, "previous": previous})


def test_version_scope_and_ambiguous_parts(care):
    t = new(care).json()
    assert t["suggestion"]["code"] is None and t["suggestion"]["candidates"] == ["P201", "P202"]
    assert new(care).json()["id"] == t["id"]
    assert new(care, problem="另一份申请").status_code == 409
    assert confirm(care, code="P101").status_code == 422
    assert confirm(care, qty=2).status_code == 422
    assert confirm(care, qty=True).status_code == 422
    assert act(care, "issue", "decision", 1, approve=True).status_code == 409
    assert new(care, "old", "SO-1003-1", "P201").json()["suggestion"]["code"] is None
    assert new(care, "by-code", "SO-1003-1", "少了P101").json()["suggestion"]["code"] == "P101"
    assert new(care, "unknown", "unknown").status_code == 404


def test_delivery_hold_and_deadline(care):
    new(care, ref="SO-1002-1")
    blocked = confirm(care).json()
    assert blocked["status"] == "waiting" and "YT1002B" in blocked["reason"]
    assert act(care, "issue", "decision", 2, approve=True).status_code == 409
    assert care.post(BASE + "/lines/SO-1002-1/parcels/B/receive").json()["delivered"]
    assert confirm(care, revision=2).json()["status"] == "review"
    new(care, "late", "SO-1005-1")
    assert confirm(care, "late").json()["status"] == "manual"
    assert act(care, "late", "close", 2).json()["status"] == "closed"


def test_stock_recheck_and_logistics(care):
    new(care)
    proposal = confirm(care).json()
    assert proposal["proposal"]["warehouse"] == "杭州仓"
    with db.connect() as c:
        c.execute(
            "UPDATE care.stock SET available=0, version=version+1 WHERE code='P201' AND warehouse='杭州仓'"
        )
    changed = act(care, "issue", "decision", 2, approve=True).json()
    assert changed["status"] == "review" and changed["proposal"]["warehouse"] == "广州仓"
    assert not changed["replacement"]
    assert act(care, "issue", "decision", 2, approve=True).status_code == 409
    assert act(care, "issue", "decision", 3, approve=True).json()["status"] == "allocated"
    assert act(care, "issue", "receive", 4).status_code == 409
    assert act(care, "issue", "ship", 4, tracking="AB-100").json()["status"] == "shipped"
    received = act(care, "issue", "receive", 5).json()
    assert received["status"] == "received" and received["replacement"]["tracking"] == "AB-100"
    assert len(received["actions"]) == 6
    assert act(care, "issue", "receive", 5).status_code == 409


def test_concurrent_requests_and_partial_claims(care):
    def approve(key):
        return act(care, key, "decision", 2, approve=True).json()["status"]

    for key in ("one", "two"):
        new(care, key, problem="缺2个合页")
        assert confirm(care, key, "P203", 2).json()["status"] == "review"
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(approve, ["one", "two"])) == ["allocated", "covered"]
    new(care, "third", problem="总共少3个合页")
    assert confirm(care, "third", "P203", 3).json()["proposal"]["qty"] == 1
    assert approve("third") == "allocated"
    with db.connect() as c:
        assert (
            c.execute("SELECT available FROM care.stock WHERE code='P203' AND warehouse='杭州仓'").fetchone()[
                "available"
            ]
            == 21
        )
    stats = query(care, "缺件率").json()
    assert stats["rows"][0]["current"]["n"] == 7


def test_model_arg_validation_and_fallback(care, monkeypatch):
    from stockpilot import llm

    assert care.get(BASE + "/inference").json() == {"model": None, "available": False}
    monkeypatch.setenv("LLM_URL", "http://example.invalid")

    def infer(messages, choices, model):
        codes = choices
        assert "UNKNOWN" in choices
        assert "P201" in codes and "P101" not in codes
        assert "SO-1001" not in str(messages)
        return "P101"

    monkeypatch.setattr(llm, "complete", infer)
    assert new(care, problem="柜子宽的一边没法悬挂衣服").json()["suggestion"]["code"] is None

    monkeypatch.setattr(llm, "complete", lambda *args, **kw: "P201")
    assert new(care, "ambiguous", problem="挂衣服用的管子没给").json()["suggestion"]["code"] is None
    monkeypatch.setattr(llm, "complete", lambda *args, **kw: "P203")
    t = new(care, "guess", problem="柜门里面可以活动的五金没给").json()
    assert t["suggestion"]["code"] == "P203" and t["code"] is None
    assert t["status"] == "clarify" and t["replacement"] is None
    assert act(care, "guess", "decision", 1, approve=True).status_code == 409
    corrected = confirm(care, "guess", "P202").json()
    assert corrected["status"] == "review" and corrected["code"] == "P202"

    def offline(*args, **kwargs):
        raise ValueError("unavailable")

    monkeypatch.setattr(llm, "complete", offline)
    assert "不可用" in new(care, "y", problem="没法悬挂衣服").json()["suggestion"]["method"]
    assert new(care, "z", problem="P201").json()["suggestion"]["method"] == "配件编号"


def test_question_and_evidence(care):
    stats = query(care, "最近30天各仓库缺件率").json()
    assert stats["rows"][0]["current"] == {"n": 5, "d": 16, "value": 31.25}
    assert stats["rows"][0]["bucket"] == "杭州仓"
    assert all(t["issue"] == "missing" for t in stats["cases"])
    assert stats["breakdown"][0]["code"] == "P201" and stats["breakdown"][0]["orders"] == 3
    assert "count(DISTINCT order_no)" in stats["sql"]
    result = query(care, "最近一个月哪个仓库的衣柜缺件率最高？").json()
    assert result["params"]["category"] == "衣柜" and "衣柜" not in result["sql"]
    follow = query(care, "那按型号呢？", result["plan"]).json()
    assert follow["plan"]["category"] == "衣柜" and follow["plan"]["dimension"] == "model"
    assert query(care, "近30天各品类错件率").status_code == 200
    assert query(care, "按型号看缺件投诉率").status_code == 200
    plan = query(care, "最近两周衣柜的缺件投诉率为什么上涨？").json()["plan"]
    assert plan["days"] == 14 and plan["category"] == "衣柜" and plan["metric"] == "reported"
    assert query(care, "各仓库平均补发成本").json()["unit"] == "元"
    assert query(care, "今日销售额").status_code == 422
    assert query(care, "近30天神秘仓缺件率").status_code == 422
    assert query(care, "缺件率 DROP TABLE").status_code == 422
    assert query(care, "缺件率和错件率").status_code == 422
    assert query(care, "近1天缺件率").json()["rows"][0].get("current") is None


def test_import_is_atomic_and_scope_is_deduplicated(care):
    line = {
        "ref": "item1",
        "order_no": "SO-1001",
        "model": "WD-01",
        "edition": "V2",
        "warehouse": "杭州仓",
        "units": 1,
        "parcels": [{"box": s, "tracking": "YT" + s, "delivered": "2026-06-01"} for s in ["A", "B"]],
    }

    def send(*lines):
        return care.post(BASE + "/intake", json={"lines": lines})

    assert send(line, dict(line, ref="item2", parcels=line["parcels"][:1])).status_code == 422
    assert care.get(BASE + "/lines/item1").status_code == 404
    assert send(line).status_code == 200
    assert send(line).status_code == 409
    new(care, "same-1", "item1")
    new(care, "same-2", "item1")
    assert query(care, "缺件率").json()["rows"][0]["current"]["d"] == 32
    assert query(care, "近1天缺件投诉率").json()["rows"][0]["current"] == {"n": 1, "d": 1, "value": 100}
    assert query(care, "近1天缺件率").json()["rows"][0]["current"]["n"] == 0


def test_approval_access_and_rejection(care, monkeypatch):
    new(care)
    confirm(care)
    monkeypatch.setenv("REVIEW_KEY", "review")
    assert act(care, "issue", "decision", 2, approve=True).status_code == 403
    assert care.post(BASE + "/intake", json={}).status_code == 403
    assert care.get(BASE + "/history").status_code == 200
    assert care.post(BASE + "/logistics", json=PARCEL_EVENT).status_code == 403
    response = care.post(
        BASE + "/cases/issue/decision",
        json={"approve": False, "revision": 2},
        headers={"X-Review-Key": "review"},
    )
    assert response.json()["status"] == "rejected"
    assert response.json()["replacement"] is None


def test_scoped_queue_and_unrecognized_window(care):
    active = care.get(BASE + "/workspace", params={"search": "SO-1002", "state": ["waiting", "manual"]})
    assert [t["id"] for t in active.json()["tickets"]] == ["CS-103"]
    assert not care.get(BASE + "/workspace", params={"search": "DOESNOTEXIST"}).json()["tickets"]
    assert query(care, "近30天和近90天的缺件率").status_code == 422


def test_recheck_deadline_and_stock(care, monkeypatch):
    new(care)
    confirm(care)
    monkeypatch.setenv("BUSINESS_DATE", "2026-07-02")
    expired = act(care, "issue", "decision", 2, approve=True).json()
    assert expired["status"] == "manual" and expired["replacement"] is None
    monkeypatch.setenv("BUSINESS_DATE", "2026-06-01")
    with db.connect() as c:
        c.execute("UPDATE care.stock SET available=0 WHERE code='P201'")
    no_stock = confirm(care, revision=3).json()
    assert no_stock["status"] == "manual" and no_stock["proposal"] is None


def test_care_permissions(care, monkeypatch):
    from stockpilot import identity

    monkeypatch.setattr(identity, "enabled", lambda: True)
    monkeypatch.setattr(
        identity,
        "principal",
        lambda token: (token, {"analyst", "reviewer"} if token == "a" else {"reviewer"}),
    )
    care.headers.update({"X-API-Key": "a"})
    assert new(care).status_code == 200
    assert confirm(care).json()["status"] == "review"
    assert act(care, "issue", "decision", 2, approve=True).status_code == 403
    care.headers.update({"X-API-Key": "b"})
    assert new(care, "another").status_code == 403
    assert query(care, "缺件率").status_code == 403
    assert care.post(BASE + "/intake", json={}).status_code == 403
    assert care.get(BASE + "/history").status_code == 403
    assert care.post(BASE + "/logistics", json=PARCEL_EVENT).status_code == 403
    assert act(care, "issue", "decision", 2, approve=True).json()["status"] == "allocated"


def test_concurrent_stock_consumption_only_rechecks_approved_terms(care):
    for key, ref in (("first", "SO-1001-1"), ("second", "SO-2004-1")):
        new(care, key, ref)
        assert confirm(care, key).json()["status"] == "review"
    for key in ("first", "second"):
        assert act(care, key, "decision", 2, approve=True).json()["status"] == "allocated"
    new(care, "third", "SO-2002-1")
    confirm(care, "third")
    with db.connect() as c:
        c.execute("UPDATE care.stock SET unit_fen=unit_fen+1 WHERE code='P201'")
    assert act(care, "third", "decision", 2, approve=True).json()["status"] == "review"


def test_replayed_delivery_updates(care):
    def send(**event):
        return care.post(BASE + "/logistics", json={"occurred": "2026-06-01", **event})

    parcel = {
        "kind": "parcel_delivered",
        "ref": "SO-1002-1",
        "event": "EP1",
        "box": "B",
        "tracking": "YT1002B",
    }
    assert send(**dict(parcel, tracking="bad")).status_code == 409
    assert send(**parcel).json()["applied"]
    assert not send(**parcel).json()["applied"]
    assert send(**dict(parcel, box="A")).status_code == 409
    new(care)
    confirm(care)
    act(care, "issue", "decision", 2, approve=True)
    arrival = {"kind": "received", "ticket": "issue", "event": "ER1", "tracking": "TRACK"}
    assert send(**arrival).status_code == 409
    assert send(**arrival, occurred="2026-06-02").status_code == 422
    assert send(**arrival, occurred="2026-05-31").status_code == 409
    assert send(**dict(arrival, kind="dispatched", event="ES1")).json()["applied"]
    assert send(**dict(arrival, tracking="bad")).status_code == 409
    assert send(**arrival).json()["applied"]
    assert not send(**arrival).json()["applied"]
    assert care.get(BASE + "/cases/issue").json()["status"] == "received"


def test_match_dimensions_and_expected_not_received(care, monkeypatch):
    from stockpilot.care import retrieval

    def no_ranking(*args):
        raise AssertionError("小清单不需要全文排序")

    monkeypatch.setattr(retrieval, "lexical", no_ranking)
    for i, (text, expected) in enumerate(
        [
            ("长挂衣杆没给", "P201"),
            ("短挂衣杆缺了", "P202"),
            ("挂衣杆 ４５０ 毫米", "P202"),
            ("左手边衣通", "P201"),
            ("九十厘米的横杆", "P201"),
            ("M6螺钉", "P204"),
            ("M8螺丝", None),
            ("M6螺钉和合页都没给", None),
            ("少P201和短杆", None),
            ("缺右侧90厘米挂衣杆", None),
            ("不是螺丝，是合页", "P203"),
            ("有个东西不知道叫什么", None),
        ]
    ):
        assert new(care, f"spec-{i}", problem=text).json()["suggestion"]["code"] == expected
    for i, (text, expected) in enumerate(
        [
            ("实收P202，应发P201", "P201"),
            ("要的是短杆，发来了长杆", "P202"),
            ("收到长杆，发错了", None),
            ("收到P101", None),
        ]
    ):
        t = new(care, f"wrong-{i}", problem=text, issue="wrong").json()
        assert t["suggestion"]["code"] == expected
        assert t["code"] is None and t["status"] == "clarify"
    with db.connect() as c:
        c.execute("UPDATE care.bom SET spec='{}'")
    assert new(care, "legacy", problem="右边的衣通").json()["suggestion"]["code"] == "P202"


def test_quality_time_series_and_totals(care):
    from datetime import date

    from stockpilot.care.analysis import Plan, window

    plan = Plan(metric="missing", period="last_month")
    assert window(plan, date(2024, 3, 31)) == {
        "begin": date(2024, 1, 1),
        "start": date(2024, 2, 1),
        "end": date(2024, 2, 29),
    }
    d = query(care, "上个月各仓库缺件率趋势").json()
    assert d["params"] == {"begin": "2026-04-01", "start": "2026-05-01", "end": "2026-05-31"}
    for r in d["rows"]:
        series = r["series"]
        assert [p["start"] for p in series] == sorted(p["start"] for p in series)
        assert sum(p["d"] for p in series) == r["current"]["d"]
        assert sum(p["n"] for p in series) == r["current"]["n"]
    week = query(care, "那近7天按周呢", d["plan"]).json()
    assert week["params"]["start"] == "2026-05-26"
    assert week["plan"]["grain"] == "week" and week["plan"]["period"] == "rolling"
    assert {p["start"] for row in week["rows"] for p in row["series"]} == {"2026-05-26"}
    totals = query(care, "近30天补发费用合计").json()
    mean = query(care, "近30天平均补发费用").json()["rows"][0]["current"]
    assert mean["d"] > 1 and totals["rows"][0]["current"]["value"] == mean["n"] / 100
    assert mean["value"] == round(mean["n"] / mean["d"] / 100, 2)
    assert query(care, "近30天和上个月缺件率").status_code == 422
    assert query(care, "近30天按周每天的缺件率").status_code == 422
    for direction, sign in [("上升最多", 1), ("下降", -1)]:
        d = query(care, "最近30天哪个仓库缺件率" + direction).json()
        changes = [(r["current"]["value"] - r["previous"]["value"]) * sign for r in d["rows"]]
        assert changes == sorted(changes, reverse=True) and all(x > 0 for x in changes)
        assert all(t["bucket"] in {r["bucket"] for r in d["rows"]} for t in d["cases"])
        if sign == 1:
            assert changes


def test_verified_staff_buckets_use_route_templates(care, monkeypatch):
    from stockpilot import identity, operations

    allow = operations.permitted
    monkeypatch.setattr(identity, "enabled", lambda: True)
    monkeypatch.setattr(identity, "principal", lambda token: (token, {"analyst"}))
    monkeypatch.setattr(operations, "permitted", lambda bucket: allow(bucket, 1))

    def post(who, key):
        return care.post(
            BASE + f"/cases/{key}/advice",
            headers={"X-API-Key": who},
            json={"revision": 1, "code": "P201", "claimed": 1},
        ).status_code

    assert post("a", "CS-101") == 200
    assert post("a", "CS-102") == 429
    assert post("b", "CS-101") == 200
    assert (
        care.post(BASE + "/analysis", headers={"X-API-Key": "a"}, json={"question": "缺件率"}).status_code
        == 200
    )


INVESTIGATE = BASE + "/analysis/investigate"


def test_investigation_uses_analyst_scope_and_read_only_snapshot(care, monkeypatch):
    from stockpilot import identity
    from stockpilot.care import investigation

    def records():
        with db.connect() as c:
            return [
                c.execute(f"SELECT * FROM care.{table} ORDER BY 1,2").fetchall()
                for table in ("stock", "cases", "replacements", "actions")
            ]

    before = records()
    d = query(care, "上个月按型号看杭州仓缺件投诉率").json()
    row = next(r for r in d["rows"] if r["bucket"] == "WD-01 · V2")
    body = {"plan": d["plan"], "bucket": row["bucket"]}
    result = care.post(INVESTIGATE, json=body).json()
    assert result["overall"] == {k: row[k] for k in ("previous", "current")}
    assert result["period"] == {**d["params"], "bucket": row["bucket"]}
    assert result["focus"] == [] and result["lead"]["current"] == 3
    assert "P201" in result["lead"]["label"] and result["tickets"] == ["EX-001", "EX-005", "EX-007"]
    assert records() == before
    bad = care.post(INVESTIGATE, json={**body, "bucket": "x' OR true --"}).json()
    assert bad["status"] == "insufficient" and not bad["steps"]
    assert care.post(INVESTIGATE, json={"plan": {"metric": "missing"}}).status_code == 422
    assert care.post(INVESTIGATE, json={**body, "sql": "SELECT 1"}).status_code == 422
    monkeypatch.setattr(investigation, "MAX_RECORDS", 2)
    assert care.post(INVESTIGATE, json=body).status_code == 422
    monkeypatch.setattr(identity, "enabled", lambda: True)
    monkeypatch.setattr(identity, "principal", lambda token: ("viewer", {"viewer"}))
    assert care.post(INVESTIGATE, headers={"X-API-Key": "viewer"}, json=body).status_code == 403


def test_investigation_split_chronology_and_order_deduplication(care, monkeypatch):
    from stockpilot import llm

    monkeypatch.setenv("LLM_URL", "http://example.invalid")
    monkeypatch.setattr(llm, "complete", lambda *a, **kw: pytest.fail("no model needed"))
    body = {
        "plan": {"metric": "reported", "dimension": "model", "warehouse": "杭州仓"},
        "bucket": "WD-01 · V2",
    }
    with db.connect() as c:
        c.execute("TRUNCATE care.cases CASCADE")
    stable = care.post(INVESTIGATE, json=body).json()
    assert stable["status"] == "stable" and not stable["steps"] and not stable["usage"]["calls"]
    with db.connect() as c:
        c.execute("UPDATE care.parcels SET delivered='2026-05-26' WHERE ref='SO-1001-1' AND box='A'")
        c.execute("""INSERT INTO care.cases(id,ref,issue,problem,owner_name,code,claimed,status,
            reason,suggestion,opened) SELECT 'claim-' || i,'SO-1001-1','missing','挂衣杆','qa','P201',
            1,'closed','核对签收','{}','2026-05-28' FROM generate_series(1,30) i""")
    result = care.post(INVESTIGATE, json=body).json()
    assert result["lead"]["tool"] == "核对分箱签收"
    assert result["lead"]["current"] == result["overall"]["current"]["n"] == len(result["tickets"]) == 1
    assert result["lead"]["residual"]["current"]["n"] == 0
    assert result["mode"] == "direct" and len(result["steps"]) == 1
    # One additional claim beyond the 25 examples invalidates an order-wide finding.
    for code, opened in [("P203", "2026-05-28"), ("P201", "2026-05-30"), ("P201", "2026-05-26")]:
        with db.connect() as c:
            c.execute("UPDATE care.cases SET code=%s,opened=%s WHERE id='claim-9'", (code, opened))
        r = care.post(INVESTIGATE, json=body).json()
        assert r["status"] == "inconclusive" and r["lead"] is None and not r["tickets"]


def test_investigation_model_uses_previous_observations_only(care, monkeypatch):
    import json

    from stockpilot import llm
    from stockpilot.care import investigation as inv

    trace = []

    def choose(messages, *, choices, **options):
        data = json.loads(messages[1]["content"])
        assert not any(
            s in str(data) for s in ("EX-", "SO-", "CS-", "YT", "挂衣杆", "演示", "P201", "杭州仓")
        )
        assert not set(trace).intersection(choices)
        assert [x["工具"] for x in data["已核查"]] == trace
        if trace:
            assert data["已核查"][0]["本期匹配订单"] == 0
        tool = next(x for x in (inv.PARCEL, inv.WAREHOUSE, inv.MODEL, inv.PART) if x in choices)
        trace.append(tool)
        return tool

    monkeypatch.setenv("LLM_URL", "http://example.invalid")
    monkeypatch.setattr(llm, "complete", choose)
    d = query(care, "近30天各仓库缺件投诉率").json()
    assert not trace
    result = care.post(INVESTIGATE, json={"plan": d["plan"]}).json()
    assert trace == [inv.PARCEL, inv.WAREHOUSE, inv.MODEL]
    assert result["mode"] == "model" and result["usage"]["calls"] == len(trace)
    assert result["overall"]["current"] == {"n": 8, "d": 32, "value": 25.0}
    assert result["focus"] == ["杭州仓", "WD-01 · V2"]
    assert result["steps"][-1]["source"] == "constraint"
    assert len(result["steps"]) <= inv.MAX_STEPS
    assert result["lead"]["tool"] == inv.PART and result["lead"]["residual"]["current"]["n"] == 0


@pytest.mark.parametrize("offline", [False, True])
def test_investigation_falls_back_once(care, monkeypatch, offline):
    import httpx

    from stockpilot import llm

    body = {"plan": {"metric": "reported", "warehouse": "广州仓"}}
    baseline = care.post(INVESTIGATE, json=body).json()
    assert baseline["mode"] == "rules" and not baseline["usage"]["calls"]

    def invalid(*a, **kw):
        if offline:
            raise httpx.ReadTimeout("offline")
        return "批准补发"

    monkeypatch.setenv("LLM_URL", "http://example.invalid")
    monkeypatch.setattr(llm, "complete", invalid)
    r = care.post(INVESTIGATE, json=body).json()
    assert r["mode"] == "fallback" and r["usage"]["calls"] == 1
    assert r["steps"] == baseline["steps"] and r["lead"] == baseline["lead"]


def test_investigation_stops_when_one_check_covers_increase(care, monkeypatch):
    from stockpilot import llm
    from stockpilot.care import investigation as inv

    monkeypatch.setenv("LLM_URL", "http://example.invalid")
    plan = {"metric": "reported", "dimension": "model", "warehouse": "杭州仓"}
    body = {"plan": plan, "bucket": "WD-01 · V2"}

    def choose_part(messages, *, choices, **kwargs):
        assert choices == [inv.PARCEL, inv.PART]
        return inv.PART

    monkeypatch.setattr(llm, "complete", choose_part)
    r = care.post(INVESTIGATE, json=body).json()
    assert [s["tool"] for s in r["steps"]] == [inv.PART]
    assert r["lead"]["current"] == r["overall"]["current"]["n"] == 3
    assert r["lead"]["residual"]["current"]["d"] == r["overall"]["current"]["d"]
    with db.connect() as c:
        c.execute("UPDATE care.parcels SET delivered='2026-05-26' WHERE ref='SO-2001-1' AND box='A'")
        c.execute("UPDATE care.cases SET opened='2026-05-28' WHERE id='EX-001'")
    monkeypatch.setattr(llm, "complete", lambda *args, **kwargs: inv.PARCEL)
    r = care.post(INVESTIGATE, json=body).json()
    assert [s["tool"] for s in r["steps"]] == [inv.PARCEL, inv.PART]
    assert r["steps"][0]["current"] == 0 and r["lead"]["current"] == 3
