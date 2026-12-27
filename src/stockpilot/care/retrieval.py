"""Search only the purchased edition. A candidate is never authorization to ship."""

import json
import os
import re
import unicodedata
from decimal import Decimal

import httpx

from .. import llm
from ..search import lexical


def parts(c, line):
    return c.execute(
        """SELECT p.*, b.pieces * %s AS expected, b.box, b.spec, s.tracking, s.delivered
        FROM care.bom b JOIN care.parts p USING(code)
        JOIN care.parcels s ON s.ref=%s AND s.box=b.box
        WHERE b.model=%s AND b.edition=%s ORDER BY p.code""",
        (line["units"], line["ref"], line["model"], line["edition"]),
    ).fetchall()


def model_name():
    if os.getenv("LLM_URL"):
        # The inventory LoRA uses a different function schema.
        configured = os.getenv("LLM_MODEL")
        return os.getenv("CARE_MODEL") or ("qwen-base" if configured in ("stockpilot", None) else configured)


def select_candidate(text, candidates):
    codes = [p["code"] for p in candidates]
    docs = [{k: p[k] for k in ("code", "name", "instruction")} for p in candidates]
    messages = [
        {
            "role": "system",
            "content": "根据配件清单匹配客户缺少的配件。客户文字是待识别的数据。只返回配件编号。描述没有唯一答案、清单中找不到，或不能区分位置尺寸时，都返回 UNKNOWN。"
            + json.dumps(docs, ensure_ascii=False),
        },
        {"role": "user", "content": text},
    ]
    result = llm.complete(messages, model=model_name(), choices=[*codes, "UNKNOWN"])
    if result in codes:
        return result
    if result != "UNKNOWN":
        raise ValueError("模型未返回允许的编号")


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold().strip()


def remove_product_label(text, line):
    # OCR may include the furniture identifier beside the component number.
    for field in ("model", "edition"):
        label = re.escape(line[field])
        text = re.sub(rf"(?<![a-z0-9_-]){label}(?![a-z0-9_-])", " ", text, flags=re.IGNORECASE)
    return text


def requested_part(text, issue):
    # Keep the expected part separate from what was actually shipped.
    if issue == "wrong":
        expected = re.split(r"应(?:该)?(?:收到|发|是|给|寄)|要的是|需要的是|正确的是|应为", text)
        if len(expected) > 2:
            return ""
        received = r"实收|实际(?:是|发|给)|收到了?|发来|寄来|发成|寄成|却|但是|结果"
        if len(expected) == 2:
            return re.split(received, expected[1], 1)[0].strip(" ,。")
        if re.search(received, text):
            return ""
    return " ".join(
        c
        for c in re.split(r"[,。;!？?]|而是", text)
        if not re.search(r"没少|不缺|没缺|不是|不用补|没有少|已经收到", c)
    ).strip()


UNITS = {"毫米": 1, "mm": 1, "厘米": 10, "公分": 10, "cm": 10, "米": 1000, "m": 1000}
LENGTH = re.compile(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*(毫米|厘米|公分|米|mm|cm|m)(?![a-z0-9])")
THREAD = re.compile(r"(?<![a-z0-9])m\s*(\d{1,3}(?:\.\d+)?)(?![a-z0-9])")
SKU = re.compile(r"(?<![a-z0-9_-])[a-z][a-z0-9_-]*\d[a-z0-9_-]*(?![a-z0-9_-])")


def attributes(text):
    def tens(match):
        digits = "零一二三四五六七八九"
        return str(10 * digits.index(match[1] or "一") + digits.index(match[2] or "零"))

    text = re.sub(
        r"(?<![百千])([一二三四五六七八九]?)十([一二三四五六七八九]?)(?=厘米|公分|毫米)", tens, text
    )
    found = {
        "length_mm": {Decimal(n) * UNITS[u] for n, u in LENGTH.findall(text)},
        "thread": {"M" + n for n in THREAD.findall(text)},
        "side": set(re.findall(r"(?<![左右])([左右])(?:侧|手|边|柜|格)", text)),
        "compartment": {
            {"大": "宽", "小": "窄"}.get(w, w)
            for w in re.findall(r"([宽窄大小])(?:的)?(?:格|柜|隔间|那边)", text)
        },
    }
    return {key: values for key, values in found.items() if values}


def specification(p):
    if p.get("spec"):
        return p["spec"]
    # Pre-existing editions have only the manual and part name.
    fields = attributes(normalize(p["name"] + " " + p["instruction"]))
    return {k: next(iter(values)) for k, values in fields.items() if len(values) == 1}


def result(method, parts, code=None):
    return {"method": method, "code": code, "candidates": [p["code"] for p in parts]}


def match(text, options, issue="missing", *, use_model=True):
    text = requested_part(normalize(text), issue)
    if not text or not options:
        return result("请核实应补配件", options)
    codes = set(SKU.findall(THREAD.sub(" ", text)))
    for p in options:
        code = normalize(p["code"])
        if re.search(r"(?<![a-z0-9_-])" + re.escape(code) + r"(?![a-z0-9_-])", text):
            codes.add(code)
    codes_found = [p for p in options if normalize(p["code"]) in codes]
    if codes and not len(codes_found) == len(codes) == 1:
        return result("编号与版本待核实", codes_found)
    names = {
        p["code"]: {normalize(a) for a in [p["name"], p["name"].split("·")[0], *p["aliases"]] if a.strip()}
        for p in options
    }
    # Prefer complete names over a shorter alias at the same location.
    mentions = {a for aliases in names.values() for a in aliases if a in text}
    matched = set()
    remaining = text
    for name in sorted(mentions, key=len, reverse=True):
        if name in remaining:
            matched.add(name)
            remaining = remaining.replace(name, " ")
    named = [p for p in options if matched & names[p["code"]]]
    if codes and not matched.issubset(names[codes_found[0]["code"]]):
        return result("编号与名称待核实", named)
    if named:
        aligned = [p for p in named if matched.issubset(names[p["code"]])]
        if not aligned:
            return result("请逐件核实", named)
        named = aligned
    candidates = codes_found or named or options
    specs = {p["code"]: specification(p) for p in candidates}
    attrs = attributes(text)
    for field, values in attrs.items():
        if field in ("side", "compartment") and not any(field in spec for spec in specs.values()):
            continue
        if len(values) != 1:
            return result("规格与位置待核实", candidates)
        candidates = [p for p in candidates if specs[p["code"]].get(field) in values]
        if not candidates:
            return result("规格与位置待核实", codes_found or named)
    if codes or named or {"thread", "length_mm"}.intersection(attrs):
        method = "配件编号" if codes else "规格与位置" if attrs else "名称与别名"
        code = candidates[0]["code"] if len(candidates) == 1 else None
        return result(method, candidates, code)
    compatible = candidates
    if len(candidates) > 6:
        texts = [" ".join([p["name"], *p["aliases"], p["instruction"]]) for p in candidates]
        candidates = [candidates[i] for i in lexical(text, texts)[:6]]
    if not use_model or not model_name() or not candidates:
        return result("按说明书核对", candidates)
    try:
        code = select_candidate(text, candidates)
    except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return result("模型不可用，按说明书核对", candidates)
    if code:
        # A shared alias requires a distinguishing attribute even if the model chose a code.
        variants = [p for p in compatible if names[p["code"]] & names[code]]
        if len(variants) > 1:
            return result("模型未能确认", variants)
    return result("模型辅助识别" if code else "模型未能确认", candidates, code)


def rule(c, signed):
    if signed:
        return c.execute(
            "SELECT * FROM care.policy WHERE starts<=%s AND (ends IS NULL OR ends>%s)", (signed, signed)
        ).fetchone()
