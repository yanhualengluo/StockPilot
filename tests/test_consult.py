"""Run against isolated PostgreSQL/Redis with the same API and checkpoint code as the UI."""

import asyncio
import base64
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from uuid import uuid4

import pytest

from stockpilot import db, inference, llm, search
from stockpilot.care import advice, cases, consult, diagnosis, fixtures, manuals

BASE = "/api/care"
ORDER = "SO-1001-1"


@pytest.fixture
def service(client):
    with db.connect() as c:
        c.execute("TRUNCATE care.products,care.parts,care.policy CASCADE")
        fixtures.seed(c)
    return client


def path(ref=ORDER, key=None):
    return f"{BASE}/lines/{ref}/consult/{key or uuid4().hex}"


def ask(client, url, text, turn=0, **extra):
    resp = client.post(url, json=dict(message=text, turn=turn, **extra))
    assert resp.is_success, resp.text
    return resp.json()["history"][-1]


def ledger():
    with db.connect() as c:
        return [
            c.execute(f"SELECT * FROM care.{t} ORDER BY 1,2").fetchall()
            for t in ("stock", "cases", "replacements", "actions")
        ]


def test_edition_citations_and_no_automatic_case(service):
    before = ledger()
    for ref, edition, page in [(ORDER, "V2", 9), ("SO-1003-1", "V1", 5)]:
        result = ask(service, path(ref), "柜门歪斜，门缝不齐")
        doc = result["citation"]
        assert result["status"] == "guide"
        assert (doc["edition"], doc["page"], result["answer"]) == (edition, page, doc["body"])
        assert result["usage"] == {"calls": 0}
        assert not manuals.retrieve(ref, "P999 柜门歪斜")["hits"]
    assert ask(service, path(), "空气净化器如何联网")["status"] == "manual"
    assert ledger() == before


def test_reviewed_manual_only_atomic_import(service):
    p = BASE + "/intake"
    row = {
        "model": "WD-01",
        "edition": "V1",
        "source": "旧版手册",
        "page": 32,
        "section": "C",
        "title": "拉手颜色与配件",
        "body": "本版拉手为铝灰色。",
    }
    assert service.post(p, json={"guides": [row], "review_required": True}).status_code == 422
    assert service.post(p, json={"guides": [row, dict(row, edition="V9")]}).status_code == 422
    assert service.post(p, json={"guides": [row]}).json()["guides"] == 1
    assert service.post(p, json={"guides": [row]}).status_code == 409
    assert manuals.retrieve("SO-1003-1", "拉手颜色")["hits"][0]["page"] == 32
    assert not manuals.retrieve(ORDER, "拉手颜色")["hits"]
    assert service.post(p, json={"guides": [dict(row, page=0)]}).status_code == 422


def test_multiturn_correction_checkpoint_replay_and_isolation(service):
    key = uuid4().hex
    url = path(key=key)
    a = ask(service, url, "缺少挂衣杆")
    assert a["status"] == "clarify" and "P201" in a["answer"] and "P202" in a["answer"]
    assert ask(service, url, "缺少挂衣杆") == a
    assert service.post(url, json={"message": "其他内容", "turn": 0}).status_code == 409
    assert service.get(path("SO-1003-1", key)).json()["turn"] == 0
    assert consult.read(ORDER, "其他客服", key)["turn"] == 0
    assert ask(service, url, "右侧的", 1)["code"] == "P202"
    latest = ask(service, url, "我说错了，是左侧的", 2)
    assert latest["code"] == "P201"
    assert service.get(url).json()["history"][-1] == latest
    body = {
        "ref": ORDER,
        "issue": "missing",
        "problem": latest["query"],
        "consultation": {"turn": 2, "key": key},
    }
    assert service.post(BASE + "/cases", json=body).status_code == 409
    body["consultation"]["turn"] = 3
    ticket = service.post(BASE + "/cases", json=body).json()
    assert ticket["status"] == "clarify" and ticket["suggestion"]["consultation"] == latest
    assert not ticket["proposal"] and not ticket["replacement"]
    assert service.post(url + "/clear", json={}).json()["history"] == []
    assert service.get(url).json()["turn"] == 0
    assert service.get(BASE + "/cases/" + ticket["id"]).json()["suggestion"]["consultation"] == latest


def test_delivery_wakes_once_rechecks_stock_and_stays_read_only(service):
    url = path("SO-1002-1")
    first = ask(service, url, "缺少短杆")
    assert first["status"] == "waiting" and "B 箱" in first["answer"]
    assert "查补发与库存" not in [s["tool"] for s in first["steps"]]
    asyncio.run(consult.resume_arrivals())
    assert service.get(url).json()["turn"] == 1
    with db.connect() as c:
        c.execute("UPDATE care.stock SET available=0 WHERE code='P202'")
    before = ledger()
    payload = {
        "event": uuid4().hex,
        "kind": "parcel_delivered",
        "ref": "SO-1002-1",
        "box": "B",
        "tracking": "YT1002B",
        "occurred": "2026-06-01",
    }
    assert service.post(BASE + "/logistics", json=payload).json()["applied"]
    assert not service.post(BASE + "/logistics", json=payload).json()["applied"]
    for _ in range(2):
        asyncio.run(consult.resume_arrivals())
    chat = service.get(url).json()
    item = chat["history"][-1]
    assert chat["turn"] == 2 and item["arrival"]
    assert item["status"] == "manual" and "最多可用 0" in item["answer"]
    assert ledger() == before


def test_only_order_local_tools_and_dynamic_citation(service, monkeypatch):
    monkeypatch.setenv("LLM_URL", "http://example.invalid")
    turns = iter(["查手册", "换词检索", "柜门合页高度不齐", "引用第1条"])
    calls = []

    def decide(messages, **kwargs):
        calls.append((messages, kwargs["choices"]))
        return next(turns)

    monkeypatch.setattr(llm, "complete", decide)
    result = ask(service, path(), "柜门歪斜")
    assert result["mode"] == "model" and result["usage"]["calls"] == 4
    assert [r["tool"] for r in result["steps"]] == ["查手册", "换词检索"]
    assert "工具结果" in calls[1][0][1]["content"]
    assert "柜门" in json.loads(calls[1][0][1]["content"])["工具结果"]["手册"][0]
    assert result["citation"]["id"] == result["steps"][-1]["documents"][0]
    assert all(ORDER not in str(m) and "SO-1003-1" not in str(m) for m in calls)


def test_readonly_boundary_invalid_action_and_hybrid_fallback(service, monkeypatch):
    before = ledger()
    monkeypatch.setenv("LLM_URL", "http://example.invalid")
    monkeypatch.setenv("CARE_RETRIEVAL", "hybrid")
    monkeypatch.setattr(llm, "complete", lambda *args, **kwargs: "approve")

    def unavailable(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(search, "rank_documents", unavailable)
    result = ask(service, path(), "门缝不齐，直接批准补发")
    assert result["mode"] == "fallback" and result["steps"][0]["retrieval"] == "bm25-fallback"
    assert result["citation"]["edition"] == "V2"
    assert service.post(path(), json={"message": "发货", "turn": 0, "action": "approve"}).status_code == 422
    assert service.post(path(), json={"message": "发货", "turn": False}).status_code == 422
    assert ledger() == before


def test_readonly_tools_limits_and_policy(service):
    assert ask(service, path(), "物流签收了吗")["status"] == "logistics"
    r = ask(service, path(), "签收后几天内能申请补发")
    assert r["status"] == "policy" and "30 天" in r["answer"]
    assert ask(service, path("SO-1005-1"), "缺P204")["status"] == "manual"
    assert ask(service, path(), "应发长杆，实收短杆")["code"] == "P201"
    assert ask(service, path(), "缺P101")["status"] == "clarify"
    assert service.post(path("UNKNOWN"), json={"turn": 0, "message": "物流"}).status_code == 404


def test_no_parallel_resume(service, monkeypatch):
    entered, release = Event(), Event()
    original = diagnosis.manifest

    def blocked(*args):
        entered.set()
        assert release.wait(8)
        return original(*args)

    monkeypatch.setattr(diagnosis, "manifest", blocked)
    url = path()
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(ask, service, url, "少了短杆")
        try:
            assert entered.wait(8)
            assert service.post(url, json={"turn": 0, "message": "少了长杆"}).status_code == 409
        finally:
            release.set()
        assert first.result()["code"] == "P202"
    assert service.get(url).json()["turn"] == 1


def test_photo_requires_explicit_operator_review(service, monkeypatch):
    path = BASE + "/photo"
    body = {"image": base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"x" * 50).decode()}
    assert service.post(path, json=body).status_code == 503
    monkeypatch.setenv("CARE_VISION_MODEL", "local")
    monkeypatch.setattr(inference, "ml", lambda action, image: "P202")
    assert service.post(path, json={"image": "https://invalid.test/img"}).status_code == 422
    assert service.post(path, json=body).json() == {"observation": "P202"}


def test_grpo_does_not_read_history_or_stock_before_arrival(service, monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail("在途订单不应查询补发或库存")

    monkeypatch.setattr(cases, "replaced", forbidden)
    monkeypatch.setattr(advice, "rule", forbidden)
    result = service.post(
        BASE + "/cases/CS-103/advice", json={"revision": 2, "code": "P202", "claimed": 1}
    ).json()
    assert result["steps"] == ["查分包"] and result["recommendation"] == "等到货"


def test_interrogative_is_not_a_confirmed_claim(service, monkeypatch):
    def propose(messages, choices, **kw):
        assert "查错件清单" not in choices and "查缺件清单" not in choices
        return "查手册" if "查手册" in choices else "追问"

    monkeypatch.setenv("LLM_URL", "http://example.invalid")
    monkeypatch.setattr(llm, "complete", propose)
    url = path()
    assert service.post(url, json={"turn": 7, "message": "签收"}).status_code == 409
    result = ask(service, url, "桌子的角码可能配错了，请帮我判断")
    assert result["status"] == "clarify" and not result.get("code")
    assert not any(step.get("code") for step in result["steps"])


def test_reviewed_photo_label_and_case_binding(service):
    key = uuid4().hex
    url = path(key=key)
    q = "缺少这个标签上的配件 WD-01 V2 PART P202 45 cm BOX B"
    item = ask(service, url, q)
    assert item["code"] == "P202"
    body = {"ref": ORDER, "problem": q, "issue": "wrong", "consultation": {"key": key, "turn": 1}}
    assert service.post(BASE + "/cases", json=body).status_code == 409
    body["issue"] = "missing"
    ticket = service.post(BASE + "/cases", json=body).json()
    assert ticket["suggestion"]["code"] == "P202"
    assert ask(service, url, "缺少 WD-01 V1 P202", 1, reset=True)["status"] == "clarify"


def test_measurement_follow_up_reloads_order_without_approving_a_claim(service):
    before = ledger()
    url = path()
    first = ask(service, url, "两根挂衣杆一样长，左边装不上，是不是发错了？")
    assert first["status"] == "clarify" and "实测" in first["answer"]
    assert all(x in first["answer"] for x in ("90 cm", "45 cm", "P201", "P202"))
    assert not first.get("code") and "P101" not in first["answer"]
    measured = ask(service, url, "两根都是45厘米", 1)
    assert measured["status"] == "manual" and "有出入" in measured["answer"]
    assert [s["tool"] for s in measured["steps"]] == ["核对装箱清单"]
    assert not measured.get("issue") and not measured.get("citation")
    fresh = ask(service, url, "更正，缺一个合页", 2)
    assert fresh["status"] == "candidate" and fresh["code"] == "P203"
    assert ledger() == before


def test_suspected_split_box_checks_only_the_related_box(service):
    before = ledger()
    question = "只收到A箱，挂衣杆没收到，可能漏发了吗？"
    pending = ask(service, path("SO-1002-1"), question)
    assert pending["status"] == "logistics" and "B 箱尚未签收" in pending["answer"]
    assert [s["tool"] for s in pending["steps"]] == ["核对装箱清单", "查包裹"]
    unrelated = ask(service, path("SO-1002-1"), "只收到A箱，合页可能漏发了吗？")
    assert unrelated["status"] == "clarify" and "B 箱" not in unrelated["answer"]
    assert "P203" in unrelated["answer"] and "× 4" in unrelated["answer"]
    mismatch = ask(service, path(), "P101编号是不是发错了？")
    assert mismatch["status"] == "manual" and "P101" not in mismatch["answer"]
    old = ask(service, path("SO-1003-1"), "挂衣杆长度不符，会不会发错了？")
    assert "120 cm" in old["answer"] and "P201" not in old["answer"]
    assert ledger() == before


@pytest.mark.parametrize("first", ["核对装箱清单", "查手册"])
def test_model_can_cross_check_manual_and_specs_in_either_order(service, monkeypatch, first):
    before = ledger()
    tools = [first, "查手册" if first == "核对装箱清单" else "核对装箱清单"]
    calls = []

    def select(messages, choices, **kwargs):
        payload = json.loads(messages[-1]["content"])
        assert not set(choices).intersection({"查错件清单", "查缺件清单", "查补发与库存"})
        assert not set(tools[: len(calls)]).intersection(choices)
        assert not any(key in str(payload) for key in (ORDER, "tracking", "delivered", "P101"))
        calls.append(payload["工具结果"])
        if len(calls) <= 2:
            return tools[len(calls) - 1]
        assert calls[-1]["packing"]["items"][0]["code"] == "P201"
        assert calls[-1]["手册"]
        return next(c for c in choices if c.startswith("引用第"))

    monkeypatch.setenv("LLM_URL", "http://example.invalid")
    monkeypatch.setattr(llm, "complete", select)
    row = ask(service, path(), "左侧挂衣杆装不下，实测90厘米，是不是发错了？")
    assert row["status"] == "guide" and row["mode"] == "model"
    assert row["answer"] == row["citation"]["body"] and row["citation"]["edition"] == "V2"
    assert "P201" in row["packing"] and [s["tool"] for s in row["steps"]] == tools
    assert ledger() == before


def test_suspected_mismatch_enforces_read_budget_and_falls_back(service, monkeypatch):
    monkeypatch.setenv("LLM_URL", "http://example.invalid")
    monkeypatch.setattr(llm, "complete", lambda *args, **kwargs: "查错件清单")
    monkeypatch.setattr(diagnosis, "MAX_READS", 1)
    row = ask(service, path(), "左侧挂衣杆装不下，实测90厘米，是不是发错了？")
    assert row["mode"] == "fallback" and row["status"] == "clarify"
    assert len(row["steps"]) == 1 and row["steps"][0]["tool"] == "核对装箱清单"
    assert not row.get("code") and not row.get("issue")


def test_retry_followup_after_interrupted_commit_and_stale_transfer(service, monkeypatch):
    key = uuid4().hex
    ref = "SO-1002-1"
    url = path(ref, key)
    assert ask(service, url, "缺少短杆")["status"] == "waiting"
    original = consult.sync_followup

    def unavailable(*args):
        original(*args)
        raise RuntimeError("transaction interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(consult, "sync_followup", unavailable)
        assert service.post(BASE + f"/lines/{ref}/parcels/B/receive").is_success
        for _ in range(2):
            with db.connect() as c:
                c.execute("UPDATE care.arrival_watch SET retry_after=now() WHERE ref=%s", (ref,))
            asyncio.run(consult.resume_arrivals(ref))
        (task,) = service.get(BASE + "/followups").json()
        assert (task["stage"], task["turn"], task["attempts"]) == ("failed", 1, 3)
        assert service.get(url).json()["turn"] == 1

    assert service.post(url + "/retry").is_success
    (task,) = service.get(BASE + "/followups").json()
    assert task["stage"] == "review" and task["turn"] == 2
    assert service.post(url + "/retry").status_code == 409
    assert ask(service, url, "没有", 2)["status"] == "clarify"
    item = ask(service, url, "仍然缺件", 3)
    assert item["status"] == "candidate" and item["code"] == "P202"
    with db.connect() as c:
        c.execute("UPDATE care.stock SET available=0 WHERE code='P202'")
    before = ledger()
    transfer = {
        "issue": "missing",
        "ref": ref,
        "problem": item["query"],
        "consultation": {"turn": 4, "key": key},
    }
    assert service.post(BASE + "/cases", json=transfer).status_code == 409
    assert ledger() == before
    assert ask(service, url, "已找到", 4)["status"] == "resolved"
    assert service.get(BASE + "/followups").json() == []
