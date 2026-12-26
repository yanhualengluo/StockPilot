"""Read-only evidence and decision rules shared by the standard and experimental workflows."""

import asyncio
import json
import os
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from . import operations, policy
from .llm import complete, traced
from .query import Plan
from .tools import invoke


class Choice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    route: str
    reason: str = Field(max_length=140)


async def choose(role, goal, evidence, options, default):
    """One bounded Function Calling decision. Only the caller's tool names are legal."""
    if os.getenv("LLM_URL"):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": k,
                    "description": v,
                    "parameters": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {"reason": {"type": "string"}},
                        "required": ["reason"],
                    },
                },
            }
            for k, v in options.items()
        ]
        prompt = [
            {
                "role": "system",
                "content": f"你是{role}。{goal}。只调用一个工具。reason 用简短中文描述可核对的业务依据。",
            },
            {"role": "user", "content": json.dumps(evidence, ensure_ascii=False)},
        ]
        try:
            action = Choice(**await asyncio.to_thread(complete, prompt, tools))
            if action.route in options:
                return action.route, "Qwen3"
        except (ValueError, TypeError, httpx.HTTPError, KeyError):
            pass
    return default, "规则"


def message(role, detail):
    return {"agent": role, "detail": detail}


async def read_stock(p, multi=False):
    result = await invoke("stock_snapshot", sku=p.sku)
    target = next((r for r in result["stock"] if r["wh"] == p.wh), None)
    if not target:
        raise ValueError("目标仓商品记录缺失")
    action, origin = ("check_transfers" if target["incoming"] else "submit_snapshot"), "规则"
    if multi:
        action, origin = await choose(
            "库存分析员",
            "判断是否有在途调入需要核对，已知在途为零可直接提交",
            {k: target[k] for k in ("sku", "available", "incoming", "shortage", "warehouse")},
            {"check_transfers": "查询在途调拨明细", "submit_snapshot": "直接提交库存快照"},
            action,
        )
    notes = [message("库存分析", f"读取 {len(result['stock'])} 仓库存，目标缺口 {target['shortage']} 件")]
    if target["incoming"] or action == "check_transfers":
        resp = await invoke("transfer_status", question="在途调入", sku=p.sku, wh=p.wh)
        result["open_orders"] = [
            r for r in resp["transfers"] if r["target"] == p.wh and r["status"] == "in_transit"
        ]
        notes.append(message("库存分析", f"核对在途调拨单 {len(result['open_orders'])} 张，缺口已扣除在途量"))
    else:
        notes.append(message("库存分析", origin + " · 在途为零，提交快照"))
    return result, notes


async def read_policy(question, multi=False):
    queries = {
        "buffer": "调出仓可以使用在途吗，额外保留多少缓冲？",
        "cap": "每单调拨数量上限，是否可超过目的仓缺口？",
        "approval": "库存变化是否需要人工重复审批？",
    }
    required = {2: "buffer", 3: "cap", 4: "approval"}
    first = await invoke("policy_search", question=question, for_transfer=True)
    found = {h["section"]: h for h in first["hits"]}
    notes = [message("制度检索", f"初检 v{first['version']} · 命中第 {', '.join(map(str, found))} 条")]
    rounds = []
    attempted = set()
    for _ in range(3):
        missing = {
            tool: queries[tool]
            for key, tool in required.items()
            if key not in found and tool not in attempted
        }
        if not missing:
            break
        action, origin = next(iter(missing)), "规则"
        if multi:
            action, origin = await choose(
                "制度专员",
                "按风险高低选择需要补查的条款",
                {"已取得": list(found)},
                missing,
                action,
            )
        attempted.add(action)
        sub = await invoke("policy_search", question=queries[action], for_transfer=True)
        if sub["version"] != first["version"]:
            break
        rounds.append(sub.get("recall", {}))
        found.update({h["section"]: h for h in sub["hits"]})
        notes.append(message("制度检索", origin + " · 补查" + queries[action]))
    first["hits"] = list(found.values())
    first["followups"] = rounds
    return first, notes


class Offer(BaseModel):
    source: str
    qty: int = Field(ge=1)
    status: Literal["initial", "revised"] = "initial"


class SupplyAgent:
    @traced("supply_agent")
    async def offer(self, p, rows):
        dest = next(r for r in rows if r["wh"] == p.wh)
        need = min(dest["shortage"], p.requested or dest["shortage"])
        candidates = [
            r for r in rows if r["wh"] != p.wh and r["surplus"] > 0 and (not p.source or p.source == r["wh"])
        ]
        if not need or not candidates:
            return None, []
        candidates.sort(
            key=lambda r: (min(need, r["surplus"]), r["region"] == dest["region"], r["surplus"]), reverse=True
        )
        options = {
            "offer_" + r["wh"]: f"{r['warehouse']}，超安全库存 {r['surplus']} 件，{r['region']}"
            for r in candidates
        }
        action, origin = await choose(
            "调拨计划员",
            "优先满足缺口，再选择同区域的仓库。复核员将独立核对制度",
            {"区域": dest["region"], "需求": need},
            options,
            next(iter(options)),
        )
        wh = action.split("_")[1]
        stock = next(r for r in candidates if r["wh"] == wh)
        offer = Offer(source=wh, qty=min(need, stock["surplus"]))
        return offer, [message("调拨计划", f"{origin} · 初选{stock['warehouse']}提供 {offer.qty} 件")]

    def respond(self, offer, counter):
        if not counter.get("qty"):
            return None
        if offer and (offer.source, offer.qty) == (counter["source"], counter["qty"]):
            return offer
        return Offer(source=counter["source"], qty=counter["qty"], status="revised")


def checked_plan(p, rows, rules):
    current = policy.edition()
    refs = {d["section"]: d for d in rules["hits"]}
    if (
        not current
        or rules["version"] != current["version"]
        or any(refs.get(i) != policy.clauses(current)[i - 1] for i in (2, 3, 4))
    ):
        return {"reason": "缺少现行制度依据，暂停调拨。"}
    result = operations.suggest(p, rows, current)
    if p.route == "assess":
        result["assessment"] = operations.assess(p, rows, current, result)
    return result


class RiskAgent:
    @traced("risk_agent")
    async def review(self, p, rows, rules, offer):
        allowed = checked_plan(p, rows, rules)
        if not allowed.get("qty"):
            return allowed, [message("风险复核", allowed["reason"])]
        matched = offer and (offer.source, offer.qty) == (allowed["source"], allowed["qty"])
        label = "核验通过" if matched else f"要求改为 {allowed['source']} 仓 {allowed['qty']} 件"
        return allowed, [
            message("风险复核", label + f"，单次上限 {allowed['limit']} 件，保留缓冲 {allowed['buffer']} 件")
        ]


async def investigate(s):
    p = Plan(**s["plan"])
    if s.get("strategy") == "multi":
        inventory = traced("inventory_agent")(read_stock)(p, multi=True)
        policy_lookup = traced("policy_agent")(read_policy)(s["question"], multi=True)
    else:
        inventory = read_stock(p)
        policy_lookup = read_policy(s["question"])
    (stock, analysis), (rules, knowledge) = await asyncio.gather(inventory, policy_lookup)
    return {"data": stock, "rules": rules, "steps": s["steps"] + analysis + knowledge}


async def plan_transfer(s):
    p = Plan(**s["plan"])
    rows = s["data"]["stock"]
    if s.get("strategy") != "multi":
        allowed = checked_plan(p, rows, s["rules"])
        notes = []
        if allowed.get("qty"):
            notes.append(
                message("按制度选仓", f"可调 {allowed['capacity']} 件，单笔上限 {allowed['limit']} 件")
            )
        return allowed, notes

    supply = SupplyAgent()
    risk = RiskAgent()
    offer, notes = await supply.offer(p, rows)
    for _ in range(2):
        allowed, review = await risk.review(p, rows, s["rules"], offer)
        notes += review
        revised = supply.respond(offer, allowed)
        if revised is None or revised == offer:
            return allowed, notes
        notes.append(message("调拨计划", "接受复核意见并重新提交方案"))
        offer = revised
    return {"reason": "两轮协商未能达成一致，转人工核对。"}, notes
