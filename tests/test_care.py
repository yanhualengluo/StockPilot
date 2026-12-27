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

    def infer(messages, functions, model):
        codes = functions[0]["function"]["parameters"]["properties"]["code"]["enum"]
        assert "P201" in codes and "P101" not in codes
        assert "SO-1001" not in str(messages)
        return {"route": "identify_part", "code": "P101"}

    monkeypatch.setattr(llm, "complete", infer)
    assert new(care, problem="柜子宽的一边没法悬挂衣服").json()["suggestion"]["code"] is None

    monkeypatch.setattr(llm, "complete", lambda *args, **kw: {"route": "identify_part", "code": "P201"})
    t = new(care, "guess", problem="挂衣服用的管子没给").json()
    assert t["suggestion"]["code"] == "P201" and t["code"] is None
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
