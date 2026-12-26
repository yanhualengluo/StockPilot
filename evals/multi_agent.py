"""Original specialist calls and negotiation for the offline paired comparison."""

import asyncio
import json
import os
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from stockpilot import graph
from stockpilot.agents import StockPilotAgent, checked_plan, message
from stockpilot.llm import complete, traced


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


class MultiAgentBaseline(StockPilotAgent):
    strategy = "multi"
    read_stock = traced("inventory_agent")(StockPilotAgent.read_stock)
    read_policy = traced("policy_agent")(StockPilotAgent.read_policy)

    async def stock_action(self, target):
        default, _ = await super().stock_action(target)
        return await choose(
            "库存分析员",
            "判断是否有在途调入需要核对，已知在途为零可直接提交",
            {k: target[k] for k in ("sku", "available", "incoming", "shortage", "warehouse")},
            {"check_transfers": "查询在途调拨明细", "submit_snapshot": "直接提交库存快照"},
            default,
        )

    async def policy_action(self, found, missing):
        return await choose(
            "制度专员",
            "按风险高低选择需要补查的条款",
            {"已取得": list(found)},
            missing,
            next(iter(missing)),
        )

    async def plan_transfer(self, p, rows, rules):
        supply = SupplyAgent()
        risk = RiskAgent()
        offer, notes = await supply.offer(p, rows)
        for _ in range(2):
            allowed, review = await risk.review(p, rows, rules, offer)
            notes += review
            revised = supply.respond(offer, allowed)
            if revised is None or revised == offer:
                return allowed, notes
            notes.append(message("调拨计划", "接受复核意见并重新提交方案"))
            offer = revised
        return {"reason": "两轮协商未能达成一致，转人工核对。"}, notes


async def run(*, question):
    return await graph._run(MultiAgentBaseline(), question=question)
