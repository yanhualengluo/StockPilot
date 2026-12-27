import os
import re
import threading
from functools import lru_cache
from hashlib import sha256

from rank_bm25 import BM25Okapi

from .db import HOME
from .inference import ml
from .policy import clauses, edition, policy_date


def tokens(s):
    words = re.findall(r"[\u4e00-\u9fff]+|[a-z0-9]+", s.lower())
    return [w[i : i + 2] for w in words for i in range(max(1, len(w) - 1))]


def lexical(query, texts):
    scores = BM25Okapi([tokens(t) for t in texts]).get_scores(tokens(query))
    return sorted(range(len(texts)), key=lambda i: -float(scores[i]))


def mode():
    return os.getenv("RETRIEVAL", "bm25")


_guard = threading.Lock()


@lru_cache
def client():
    from pymilvus import MilvusClient

    return MilvusClient(
        uri=os.getenv("MILVUS_URI") or str(HOME / "policies.db"),
        token=os.getenv("MILVUS_TOKEN", ""),
        timeout=10,
    )


@lru_cache(maxsize=16)
def index(texts):
    identity = (os.getenv("TENANT_ID", "demo"), "bge-m3", texts)
    name = "sop_" + sha256(repr(identity).encode()).hexdigest()[:20]
    db = client()
    # A previous deployment may have stopped between collection creation and insert.
    if not db.has_collection(name):
        db.create_collection(name, dimension=1024, metric_type="COSINE", consistency_level="Strong")
    db.load_collection(name)
    existing = db.get(
        name, ids=list(range(len(texts))), output_fields=["id", "text"], consistency_level="Strong"
    )
    loaded = {item["id"]: item.get("text") for item in existing}
    missing = [i for i, text in enumerate(texts) if loaded.get(i) != text]
    if missing:
        vectors = ml("embed", texts=[texts[i] for i in missing])
        db.upsert(
            name, [{"id": i, "vector": v, "text": texts[i]} for i, v in zip(missing, vectors, strict=True)]
        )
        db.flush(name)
    return name


def backend():
    if mode() != "hybrid":
        return "bm25"
    uri = os.getenv("MILVUS_URI", "")
    return "milvus-server" if uri and not uri.endswith(".db") else "milvus-lite"


def retrieve(question, for_transfer=False):
    day = policy_date("") if for_transfer else policy_date(question)
    policy = edition(day)
    if not policy:
        return {"day": day, "version": None, "hits": [], "mode": "none"}
    docs = clauses(policy)
    texts = tuple(d["title"] + " " + d["text"] for d in docs)
    n = 3
    candidates, ranks = rank_documents(question, texts, hybrid=mode() == "hybrid", depth=n)
    # Transfer requests retrieve any missing mandatory clauses separately.
    candidates = candidates[: 2 if for_transfer else n]
    return {
        "backend": backend() if "dense" in ranks else "bm25",
        "day": day,
        "version": policy["version"],
        "mode": mode(),
        "hits": [docs[i] for i in candidates],
        "recall": {k: [docs[i]["section"] for i in v] for k, v in ranks.items()},
    }


def rank_documents(question, texts, *, hybrid, depth, rerank_limit=None, min_logit=None):
    bm = lexical(question, texts)
    n = depth
    ranks = {"bm25": bm[:n]}
    if hybrid:
        with _guard:
            name = index(texts)
            res = client().search(name, ml("embed", texts=[question]), limit=n, consistency_level="Strong")[0]
        ranks["dense"] = [int(x["id"]) for x in res]
    scores = {}
    for order in ranks.values():
        for pos, i in enumerate(order, 1):
            scores[i] = scores.get(i, 0) + 1 / (60 + pos)
    candidates = sorted(scores, key=lambda i: -scores[i])
    if "dense" in ranks:
        candidates = candidates[:rerank_limit]
        values = ml("embed", texts=[texts[i] for i in candidates], query=question)
        candidates = [
            i
            for score, i in sorted(zip(values, candidates, strict=True), reverse=True)
            if min_logit is None or score >= min_logit
        ]
    return candidates, ranks
