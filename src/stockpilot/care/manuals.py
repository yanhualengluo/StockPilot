"""Search reviewed, page-addressable instructions for one purchased edition."""

import logging
import os
import re

from .. import search
from ..observability import traced
from .storage import connect

log = logging.getLogger(__name__)
# Raw BGE reranker logit, calibrated on local development queries only.
MIN_LOGIT = -2.5


def terms(text):
    # Common question fragments alone cannot support a citation.
    return set(search.tokens(text)) - {
        "怎么",
        "如何",
        "可以",
        "能不",
        "不能",
        "什么",
        "这个",
        "那个",
        "不知",
        "知道",
        "我的",
        "一个",
        "安装",
        "问题",
        "衣柜",
        "书桌",
        "是什",
        "是不是",
        "不是",
        "是不",
        "请问",
    }


def rank(query, texts, mode):
    if mode == "hybrid":
        try:
            order, ranks = search.rank_documents(
                query, texts, hybrid=True, depth=5, rerank_limit=6, min_logit=MIN_LOGIT
            )
            return order, ranks, mode
        except Exception as exc:  # noqa: BLE001 - isolate optional inference and vector drivers
            log.warning("手册语义检索不可用，改用关键词检索 (%s)", type(exc).__name__)
            mode = "bm25-fallback"
    order = search.lexical(query, texts)
    return order, {"bm25": order[:6]}, mode


@traced("care_manual")
def retrieve(ref, query, *, original=None, mode=None):
    with connect() as c:
        c.execute("SET TRANSACTION READ ONLY")
        docs = c.execute(
            """SELECT g.* FROM care.lines l JOIN care.guides g USING(model,edition)
               WHERE l.ref=%s ORDER BY source,page,section""",
            (ref,),
        ).fetchall()
    if not docs:
        return {"mode": "empty", "hits": [], "recall": {}}
    texts = tuple(d["title"] + " " + d["body"] for d in docs)
    order, ranks, mode = rank(query, texts, mode or os.getenv("CARE_RETRIEVAL", "bm25"))
    for d in docs:
        d["id"] = f"{d['model']}/{d['edition']}/{d['source']}/{d['page']}/{d['section']}"
    # Never let a query rewrite invent evidence for another edition or part number.
    question = original or query
    numbers = set(re.findall(r"(?i)\b[A-Z]+-?\d+\b", re.sub("[\u4e00-\u9fff]", " ", question.upper())))
    hits = []
    for i in order:
        d = docs[i]
        content = texts[i] + " " + d["model"] + " " + d["edition"]
        if numbers and not numbers.issubset(set(re.findall(r"[A-Z]+-?\d+", content.upper()))):
            continue
        if not terms(query).intersection(terms(texts[i])) and mode != "hybrid":
            continue
        hits.append(d)
        if len(hits) == 3:
            break
    return {
        "mode": mode,
        "hits": hits,
        "recall": {k: [docs[i]["id"] for i in indices] for k, indices in ranks.items()},
    }
