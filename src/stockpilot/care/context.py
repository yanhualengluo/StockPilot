"""Keep the unresolved claim across turns without carrying over live order facts."""

import re

from .retrieval import attributes, normalize

CORRECTION = re.compile(r"说错|更正|改为|其实|记错|弄错|看错|不是.+是")
POLICY = re.compile(r"几天内|期限|时限|超期|过期|政策|保修期")
SHIPPING = re.compile(r"物流|签收|到齐|快递|在路上|到哪|包裹|几天到|运单")
RESOLVED = re.compile(
    r"(?:配件|东西)?(?:已经|已|刚才|刚|现在)?(?:找到了?|找着了|收齐了?|不缺了|不用补了|配件齐了)[。！! ]*"
)
STILL_MISSING = re.compile(
    r"(?:打开.*?箱|拆箱后|到齐后|确认)?[，, ]*(?:还是|仍然|仍|确实|还)?"
    r"(?:缺件?|缺少|没收到|没找到|找不到|没有找到|少了?)(?:一根|一个|一件)?[。！! ]*"
)
DETAIL_WORDS = re.compile(
    r"我|刚才|说错了?|更正一下|更正|改为|其实|看错了?|记错了?|弄错了?|应该|是|那|这|个|根|的|侧|边|格|柜|"
    r"[左右宽窄大小]|长度|厘米|公分|毫米|cm|mm|[零一二三四五六七八九十0-9.，,。!！\s]",
    re.IGNORECASE,
)


def prepare(message, topic, *, arrival=False):
    if not topic:
        return message, "new"
    if arrival:
        return topic["query"], "arrival"
    text = message.strip()
    if RESOLVED.fullmatch(text):
        return text, "resolved"
    if topic.get("phase") and re.fullmatch(
        r"(?:是的?|不是|对|不对|有|没有|没了|好的?|谢谢|嗯)[。！! ]*", text
    ):
        return text, "unclear"
    if re.search("另一个问题|重新排查|换个问题", text):
        return text, "replace"
    if (POLICY.search(text) or SHIPPING.search(text)) and not re.search(
        "缺|少|漏|错|没收到|实测|量了|收到的", text
    ):
        return text, "aside"
    if STILL_MISSING.fullmatch(text) and topic.get("issue") != "wrong":
        if topic.get("code"):
            return "缺少" + topic["code"], "confirm"
        if topic.get("anchor"):
            return "缺少" + topic["anchor"], "confirm"
    if (
        topic.get("inspect")
        and not CORRECTION.search(text)
        and re.search(r"毫米|厘米|公分|cm|mm|编号|标签|量了|实测|都是|分别是", text, re.IGNORECASE)
    ):
        # Reported measurements describe what arrived, not necessarily what was promised.
        return topic["query"][:175] + "，" + text[:174], "measurement"
    anchor = topic.get("anchor")
    if anchor and topic.get("issue"):
        clean = re.sub(r"不是[^，,。]*?[，, ]*是", "", text)
        attrs = slots(clean)
        if attrs and not DETAIL_WORDS.sub("", clean.replace(anchor, "")):
            merged = {} if CORRECTION.search(text) else topic.get("spec", {})
            suffix = " ".join({**merged, **attrs}.values())
            prefix = "缺少" if topic["issue"] == "missing" else "应发"
            return prefix + anchor + "，" + suffix, "correct" if CORRECTION.search(text) else "detail"
    if (
        topic.get("clarify")
        and not CORRECTION.search(text)
        and not re.search("少了|缺|发错|错发|应当|应该收到|要的是", text)
    ):
        return topic["query"][:175] + "，" + text[:174], "detail"
    return text, "new"


def slots(query):
    spec = {}
    for field, values in attributes(normalize(query)).items():
        suffix = {"length_mm": "毫米", "side": "侧", "compartment": "格"}.get(field, "")
        spec[field] = " ".join(str(v) + suffix for v in sorted(values))
    return spec


def update(state, result):
    previous = state.get("topic", {})
    intent = state.get("intent", "new")
    if intent in {"aside", "unclear"}:
        return previous
    if result["status"] == "resolved":
        return {}
    part = state["facts"].get("part", {})
    packing = state["facts"].get("packing", {})
    boxes = result.get("pending", [])
    if previous.get("phase") and intent == "new" and not (part or boxes or result.get("inspect")):
        return previous
    review = state["arrival"] or (previous.get("phase") == "review" and intent not in {"new", "replace"})
    if not (part or result.get("inspect") or boxes or review):
        return {}
    topic = {
        "query": state["query"],
        "issue": part.get("issue"),
        "code": part.get("code"),
        "anchor": part.get("anchor") or packing.get("anchor", ""),
        "spec": slots(state["query"]),
        "clarify": result["status"] == "clarify",
        "await_claim": bool(result.get("await_claim")),
        "inspect": bool(result.get("inspect")),
        "phase": "waiting" if boxes else "review" if review else None,
        "boxes": boxes or (previous.get("boxes", []) if review else []),
    }
    return topic
