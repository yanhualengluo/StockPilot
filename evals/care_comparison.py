"""Fixed, synthetic functional checks for both the v1.4 and the current service. No external calls."""

import inspect
import json
import os
from collections import Counter
from tempfile import TemporaryDirectory
from unittest.mock import patch

# Expected part in the purchased edition. Withhold when the request is contradictory or incomplete.
PARTS = [
    ("少了P201", "P201"),
    ("p202没收到", "P202"),
    ("少了P101", None),
    ("P201和P202都没到", None),
    ("少了两颗螺丝", "P204"),
    ("少了合页", "P203"),
    ("M6 螺丝少了两颗", "P204"),
    ("缺少m6螺钉", "P204"),
    ("缺M8螺丝", None),
    ("金属件没收到", None),
    ("缺一根挂衣杆", None),
    ("衣通不见了", None),
    ("90厘米的挂衣杆缺了", "P201"),
    ("少了45公分的横杆", "P202"),
    ("缺一根0.9米衣通", "P201"),
    ("挂衣杆450mm未到", "P202"),
    ("挂衣杆120cm没有", None),
    ("宽柜里挂衣杆没有", "P201"),
    ("右侧挂衣杆少了", "P202"),
    ("左边挂衣杆没到", "P201"),
    ("左侧45厘米的挂衣杆", None),
    ("挂衣杆长度不清楚", None),
    ("缺一根短杆", "P202"),
    ("螺丝没少，少了合页", "P203"),
    ("缺合页，不是螺丝", "P203"),
]
WRONG = [
    ("应该收到长杆，发来了短杆", "P201"),
    ("要的是短杆，收到长杆", "P202"),
    ("收到的是长杆，应该是短杆", "P202"),
    ("应发P201，实收P202", "P201"),
    ("只收到短杆，型号不对", None),
    ("发来的长杆不对", None),
    ("应发90厘米挂衣杆，收到45厘米的", "P201"),
    ("长杆和短杆错了", None),
]
# metric, dimension, period, grain, order, days. No interpretation of an unknown condition is allowed.
QUESTIONS = {
    "近30天各仓库缺件率": ("missing", "warehouse", "rolling", "summary", "value", 30),
    "最近7天各品类错件率": ("wrong", "category", "rolling", "summary", "value", 7),
    "按型号看缺件投诉率": ("reported", "model", "rolling", "summary", "value", 30),
    "各仓库平均补发成本": ("cost", "warehouse", "rolling", "summary", "value", 30),
    "最近30天各仓库缺件率趋势": ("missing", "warehouse", "rolling", "day", "value", 30),
    "近7天每天的缺件率": ("missing", "all", "rolling", "day", "value", 7),
    "近90天按周看各仓库错件率": ("wrong", "warehouse", "rolling", "week", "value", 90),
    "上月各仓库缺件率": ("missing", "warehouse", "last_month", "summary", "value", 30),
    "上个月按品类统计错件率": ("wrong", "category", "last_month", "summary", "value", 30),
    "近30天各仓库总补发成本": ("total_cost", "warehouse", "rolling", "summary", "value", 30),
    "近30天补发费用合计": ("total_cost", "all", "rolling", "summary", "value", 30),
    "最近30天哪个仓库缺件率上升最多": ("missing", "warehouse", "rolling", "summary", "rise", 30),
    "近30天各仓库缺件率下降": ("missing", "warehouse", "rolling", "summary", "fall", 30),
    "近30天缺件率和错件率": None,
    "近30天神秘仓缺件率": None,
    "近30天和近90天的缺件率": None,
    "上月销售额": None,
    "近500天各仓库错件率": None,
    "各仓库缺件率 DROP TABLE": None,
}


def score(items):
    return {
        "n": len(items),
        "correct": sum(actual == expected for actual, expected in items),
        "wrong_nonempty": sum(actual is not None and actual != expected for actual, expected in items),
    }


def compare_preview():
    from datetime import timedelta
    from itertools import product

    from stockpilot.care import advice
    from stockpilot.care.catalog import day
    from stockpilot.care.storage import connect

    # Same purchased line, inventory snapshot and suggestion interface. Count unsupported separately.
    stats = {"common": Counter(), "larger_claims": Counter()}
    with connect() as c:
        for ref, code in (("SO-1001-1", "P203"), ("SO-1004-1", "D101")):
            c.execute("UPDATE care.cases SET ref=%s WHERE id='CS-101'", (ref,))
            c.execute("UPDATE care.cases SET ref=%s,code=%s WHERE id='EX-001'", (ref, code))
            for expected in (1, 2, 4):
                c.execute("UPDATE care.bom SET pieces=%s WHERE code=%s", (expected, code))
                for age, prior, stock in product((None, 1, 31), range(expected + 1), (0, 1, 2, 4)):
                    if age is None and prior:
                        continue
                    delivered = day() - timedelta(days=age) if age else None
                    c.execute("UPDATE care.parcels SET delivered=%s WHERE ref=%s", (delivered, ref))
                    c.execute("UPDATE care.stock SET available=%s WHERE code=%s", (stock, code))
                    c.execute("DELETE FROM care.replacements WHERE ticket='EX-001'")
                    if prior:
                        c.execute(
                            """INSERT INTO care.replacements
                        VALUES ('EX-001','杭州仓',%s,%s,0,'模拟审批',%s,NULL,NULL)""",
                            (code, prior, delivered),
                        )
                    for qty in range(1, expected + 1):
                        counts = stats["common" if qty <= 2 else "larger_claims"]
                        counts["n"] += 1
                        remaining = qty - prior
                        if age is None:
                            label = "等到货"
                        elif remaining <= 0:
                            label = "已有补发"
                        elif age > 30 or remaining > stock:
                            label = "转人工"
                        else:
                            label = f"申请补{remaining}件"
                        for strategy in ("rules", "grpo"):
                            try:
                                r = advice.preview(c, "CS-101", 1, code, qty, strategy=strategy)
                            except ValueError:
                                if strategy != "grpo" or qty <= 2:
                                    raise
                                counts["grpo_unsupported"] += 1
                                continue
                            outcome = (
                                "blocked"
                                if r["blocked"]
                                else "correct"
                                if label == r["recommendation"]
                                else "wrong"
                            )
                            counts[strategy + "_" + outcome] += 1
        c.rollback()
    return stats


def run():
    from fastapi.testclient import TestClient

    from stockpilot import identity
    from stockpilot.api import app
    from stockpilot.care import advice
    from stockpilot.care.analysis import understand
    from stockpilot.care.fixtures import example_products
    from stockpilot.care.retrieval import match

    result = {}
    options = example_products()[0]["parts"]
    for issue, rows in (("missing", PARTS), ("wrong", WRONG)):
        extra = {"issue": issue} if "issue" in inspect.signature(match).parameters else {}
        result[issue] = score([(match(q, options, **extra)["code"], answer) for q, answer in rows])
    parsed = []
    for question, expected in QUESTIONS.items():
        try:
            p = understand(question, None, {}).model_dump()
            actual = (
                p["metric"],
                p["dimension"],
                p.get("period", "rolling"),
                p.get("grain", "summary"),
                p.get("order", "value"),
                p["days"],
            )
        except ValueError:
            actual = None
        parsed.append((actual, expected))
    result["analysis"] = score(parsed)
    with (
        TestClient(app) as client,
        patch.object(identity, "enabled", return_value=True),
        patch.object(identity, "principal", side_effect=lambda token: (token, {"analyst"})),
    ):
        counts = Counter()
        for _ in range(20):
            for i in range(4):
                r = client.post(
                    "/api/care/analysis",
                    json={"question": "近30天各仓库缺件率"},
                    headers={"X-API-Key": f"agent{i}"},
                )
                counts[r.status_code] += 1
        result["same_ip_4_authenticated_staff_20_requests_each"] = dict(counts)
        if "strategy" in inspect.signature(advice.preview).parameters:
            result["preview"] = compare_preview()
    return result


if __name__ == "__main__":
    import atexit

    directory = TemporaryDirectory(prefix="care-compare-")
    atexit.register(directory.cleanup)
    for key in (
        "DATABASE_URL",
        "REDIS_URL",
        "REVIEW_KEY",
        "API_KEY",
        "CARE_OLIST_DIR",
        "LLM_URL",
        "OIDC_PUBLIC_KEY_FILE",
        "TENANT_ID",
        "WMS_URL",
        "MCP_URL",
        "STOCKPILOT_LOG",
        "LANGFUSE_PUBLIC_KEY",
    ):
        os.environ.pop(key, None)
    os.environ.update(
        STOCKPILOT_HOME=directory.name, CARE_DEMO="1", MCP_SIDECAR="0", BUSINESS_DATE="2026-06-01"
    )
    print(json.dumps(run(), ensure_ascii=False, indent=2))
