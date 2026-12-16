"""Versioned demonstration SOP. The same policy defines text, citations and executable limits."""

import os
import re
from datetime import date

EDITIONS = [
    {"version": "1.0", "start": "2024-01-01", "end": "2026-01-01", "limit": 60, "buffer": 20},
    {"version": "2.0", "start": "2026-01-01", "end": None, "limit": 100, "buffer": 10},
]


def today():
    return os.getenv("BUSINESS_DATE", date.today().isoformat())


def edition(day=None):
    day = day or today()
    return next((v for v in EDITIONS if v["start"] <= day and (not v["end"] or day < v["end"])), None)


def clauses(v):
    items = [
        (
            "缺货与安全库存",
            "可用库存等于在库量减去已锁定数量。补货缺口为安全库存减去可用库存和在途调入量，最低为零。",
        ),
        (
            "调出仓保留要求",
            f"调拨后，调出仓的可用量至少保留安全库存外加 {v['buffer']} 件缓冲库存。不得从在途库存调出。",
        ),
        (
            "单次调拨上限",
            f"同一张调拨单限一个商品和一对仓库，每单最多 {v['limit']} 件，不得超过目的仓缺口。优先选择同区域且能覆盖需求的仓库。",
        ),
        (
            "审批与重新核验",
            "每笔调拨都需人工审批。审批时复核两仓库存版本与现行制度，数据发生变化时重新生成建议，再次提交审批。",
        ),
        (
            "发货与收货",
            "审批通过后扣减源仓在库，目的仓记为在途。仓库签收入库后才增加可用库存。重复签收不再入账。",
        ),
    ]
    return [
        dict(**v, id=f"SP-01 v{v['version']} §{i}", section=i, title=t, text=body)
        for i, (t, body) in enumerate(items, 1)
    ]


def policy_date(question):
    m = re.search(r"(20\d\d)(?:[年/-](\d{1,2})(?:[月/-](\d{1,2}))?)?", question)
    if m:
        return date(int(m[1]), int(m[2] or 1), int(m[3] or 1)).isoformat()
    m = re.search(r"[vV]([12])\.0", question)
    if m:
        return EDITIONS[int(m[1]) - 1]["start"]
    if "旧版" in question:
        return EDITIONS[0]["start"]
    return today()
