import re

from rank_bm25 import BM25Okapi


def tokens(s):
    words = re.findall(r"[\u4e00-\u9fff]+|[a-z0-9]+", s.lower())
    return [w[i : i + 2] for w in words for i in range(max(1, len(w) - 1))]


def lexical(query, texts):
    scores = BM25Okapi([tokens(t) for t in texts]).get_scores(tokens(query))
    return sorted(range(len(texts)), key=lambda i: -float(scores[i]))
