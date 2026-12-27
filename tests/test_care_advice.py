from itertools import product
from pathlib import Path

import pytest

from stockpilot import db
from stockpilot.care import advice, fixtures
from stockpilot.care.simulation import ACTIONS, Task


@pytest.fixture
def care(client, monkeypatch, tmp_path):
    monkeypatch.setenv("CARE_RL_CACHE", str(tmp_path / "absent.npz"))
    reset = advice.policy.cache_clear
    reset()
    with db.connect() as c:
        c.execute("TRUNCATE care.products,care.parts,care.policy CASCADE")
        fixtures.seed(c)
    yield client
    reset()


def suggest(client, ticket="CS-101", revision=1, code="P201", qty=1, *, strategy=None):
    query = f"?strategy={strategy}" if strategy else ""
    return client.post(
        f"/api/care/cases/{ticket}/advice{query}", json={"revision": revision, "code": code, "claimed": qty}
    )


def test_read_only_advice_matches_current_order_and_revision(care):
    def snapshot():
        with db.connect() as c:
            return [
                c.execute(f"SELECT * FROM care.{name} ORDER BY 1,2").fetchall()
                for name in ("stock", "cases", "actions", "replacements")
            ]

    before = snapshot()
    result = suggest(care, code="P203", qty=2).json()
    assert result == suggest(care, code="P203", qty=2, strategy="grpo").json()
    assert result["source"] == "export" and result["recommendation"] == "申请补2件" and not result["blocked"]
    assert result["steps"] == ["查分包", "查清单", "查已补数量", "查期限与库存"]
    assert suggest(care, "CS-103", 2, "P202").json()["recommendation"] == "等到货"
    assert suggest(care, "CS-104", 2, "P203").json()["recommendation"] == "转人工"
    assert suggest(care, "CS-102", 2, "D102").json()["recommendation"] == "申请补1件"
    assert suggest(care, "CS-102", 2, "D101").status_code == 409
    assert suggest(care, revision=2).status_code == 409
    assert suggest(care, code="P101").status_code == 422
    assert suggest(care, code="P203", qty=3).status_code == 422
    assert suggest(care, "EX-001", 1, "D101").status_code == 409
    assert suggest(care, code="P203", qty=3, strategy="rules").json()["recommendation"] == "申请补3件"
    assert suggest(care, code="P203", qty=5, strategy="rules").status_code == 422
    assert suggest(care, revision=2, strategy="rules").status_code == 409
    assert suggest(care, "CS-103", 2, "P202", strategy="rules").json()["recommendation"] == "等到货"
    assert suggest(care, "CS-104", 2, "P203", strategy="rules").json()["recommendation"] == "转人工"
    assert before == snapshot()


def test_wrong_rl_suggestion_is_not_forwarded(care, monkeypatch):
    with db.connect() as c:
        c.execute("UPDATE care.stock SET available=0 WHERE code='P201'")
    assert suggest(care).json()["recommendation"] == "转人工"
    monkeypatch.setattr(advice, "policy", lambda: ("adapter", lambda observation, legal: 8))
    assert suggest(care, strategy="rules").json()["source"] == "rules"
    result = suggest(care).json()
    assert result["blocked"] and result["recommendation"] == "转人工"
    assert care.get("/api/care/cases/CS-101").json()["status"] == "clarify"


def test_default_grpo_failure_is_visible_and_rules_stay_opt_in(care, monkeypatch):
    def unavailable():
        raise ValueError("invalid policy cache")

    monkeypatch.setattr(advice, "policy", unavailable)
    result = suggest(care).json()
    assert result["source"] == "unavailable" and result["blocked"]
    assert result["recommendation"] == "转人工"
    assert suggest(care, strategy="rules").json()["source"] == "rules"
    assert suggest(care, strategy="other").status_code == 422


def test_policy_export_guards_all_supported_inputs(care, monkeypatch):
    tasks = [
        Task(False, *fields)
        for fields in product(
            (False, True), (1, 2), (1, 2, 4), (0, 1, 2), (False, True), (0, 1, 2), ("柜体", "书桌")
        )
    ]
    exported = [advice.advise(t) for t in tasks]
    for t, r in zip(tasks, exported, strict=True):
        assert r["recommendation"] == ("转人工" if r["blocked"] else ACTIONS[t.outcome()])
    cache = Path(".runtime/care-rl.npz")
    if cache.is_file():
        monkeypatch.setenv("CARE_RL_CACHE", str(cache))
        advice.policy.cache_clear()
        for task, result in zip(tasks, exported, strict=True):
            assert advice.advise(task) == dict(result, source="adapter")
