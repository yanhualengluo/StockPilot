"""Single inventory agent and its read-only decision tools."""

import asyncio

from langgraph.func import task
from langgraph.types import interrupt

from . import db, operations, policy
from .planning import understand
from .query import Plan
from .tools import invoke


def message(role, detail):
    return {"agent": role, "detail": detail}


@task
async def interpret(question, context_plan):
    # LangGraph replays the node on resume. Persist each model result before interrupting.
    plan, origin = await asyncio.to_thread(understand, question, context_plan)
    return {"plan": plan.model_dump(), "origin": origin}


def checked_plan(p, rows, rules):
    current = policy.edition()
    clauses = policy.clauses(current) if current else []
    refs = {d["section"]: d for d in rules["hits"]}
    if (
        not current
        or rules["version"] != current["version"]
        or any(refs.get(i) != clauses[i - 1] for i in (2, 3, 4))
    ):
        return {"reason": "缺少现行制度依据，暂停调拨。"}
    result = operations.suggest(p, rows, current)
    if p.route == "assess":
        result["assessment"] = operations.assess(p, rows, current, result)
    return result


class StockPilotAgent:
    strategy = "single"

    async def route(self, s):
        question = s["question"]
        preview = False
        for attempt in range(4):
            parsed = await interpret(question, s.get("previous"))
            plan = Plan(**parsed["plan"])
            if preview and plan.route == "transfer":
                plan.route = "assess"
            if plan.route not in ("assess", "transfer") or (plan.wh and plan.sku):
                break
            if attempt == 3:
                return {"status": "blocked", "answer": "未取得完整仓库和商品信息，请重新申请。"}
            more = interrupt({"status": "clarify", "answer": "请补充目标仓库和商品，例如杭州仓 SKU-1001。"})
            preview = plan.route == "assess"
            question += " " + more["text"]
        label = {
            "assess": "采购前核查",
            "query": "库存问数",
            "policy": "制度检索",
            "transfer": "调拨决策",
            "status": "调拨单查询",
        }[plan.route]
        return {
            "plan": plan.model_dump(),
            "origin": parsed["origin"],
            "question": question,
            "steps": s.get("steps", []) + [message("任务路由", label)],
        }

    async def stock_action(self, target):
        return ("check_transfers" if target["incoming"] else "submit_snapshot"), "规则"

    async def policy_action(self, found, missing):
        return next(iter(missing)), "规则"

    async def read_stock(self, p):
        result = await invoke("stock_snapshot", sku=p.sku)
        target = next((r for r in result["stock"] if r["wh"] == p.wh), None)
        if not target:
            raise ValueError("目标仓商品记录缺失")
        action, origin = await self.stock_action(target)
        notes = [message("库存分析", f"读取 {len(result['stock'])} 仓库存，目标缺口 {target['shortage']} 件")]
        if target["incoming"] or action == "check_transfers":
            resp = await invoke("transfer_status", question="在途调入", sku=p.sku, wh=p.wh)
            result["open_orders"] = [
                r for r in resp["transfers"] if r["target"] == p.wh and r["status"] == "in_transit"
            ]
            notes.append(
                message("库存分析", f"核对在途调拨单 {len(result['open_orders'])} 张，缺口已扣除在途量")
            )
        else:
            notes.append(message("库存分析", origin + " · 在途为零，提交快照"))
        return result, notes

    async def read_policy(self, question):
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
            action, origin = await self.policy_action(found, missing)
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

    async def investigate(self, s):
        p = Plan(**s["plan"])
        (stock, analysis), (rules, knowledge) = await asyncio.gather(
            self.read_stock(p), self.read_policy(s["question"])
        )
        return {"data": stock, "rules": rules, "steps": s["steps"] + analysis + knowledge}

    async def plan_transfer(self, p, rows, rules):
        allowed = checked_plan(p, rows, rules)
        notes = []
        if allowed.get("qty"):
            notes.append(
                message("按制度选仓", f"可调 {allowed['capacity']} 件，单笔上限 {allowed['limit']} 件")
            )
        return allowed, notes

    async def decide(self, s):
        p = Plan(**s["plan"])
        rec, notes = await self.plan_transfer(p, s["data"]["stock"], s["rules"])
        revision = s.get("revision", 0) + 1
        steps = s["steps"] + notes + [{"agent": "调拨决策", "detail": rec["reason"]}]
        if p.route == "assess":
            if not (assessment := rec.get("assessment")):
                return {"status": "blocked", "answer": rec["reason"], "steps": steps}
            steps[-1] = {
                "agent": "采购前核查",
                "detail": f"首笔可调 {assessment['first_qty']} 件，计入后续可调库存后仍缺 {assessment['uncovered']} 件。",
            }
            scope = f"只查{db.WH[p.source]}，" if p.source else ""
            answer = (
                f"{db.WH[p.wh]} {p.sku} 已扣除在途 {assessment['incoming']} 件，缺口 {assessment['shortage']} 件。"
                f"{scope}本次核查 {assessment['need']} 件，内部库存可覆盖 {assessment['covered']} 件，"
                f"仍缺 {assessment['uncovered']} 件。"
            )
            if assessment["first_qty"]:
                answer += f"首笔可从{db.WH[rec['source']]}调 {rec['qty']} 件。"
            if assessment["covered"] > assessment["first_qty"]:
                answer += "其余数量需另行核查和审批。"
            answer += "仅按库存估算，未占用库存。请另核运费、采购价和到货时间。"
            return {"status": "done", "answer": answer, "steps": steps, "assessment": assessment}
        if not rec.get("qty"):
            return {"status": "blocked", "answer": rec["reason"], "steps": steps, "proposal": {}}
        answer = (
            f"建议从{db.WH[rec['source']]}调拨 {rec['qty']} 件{rec['product']}至{db.WH[p.wh]}。"
            + rec["reason"]
        )
        if p.requested and p.requested != rec["qty"]:
            answer += f"申请数量为 {p.requested} 件，已按实际缺口、可调量及制度上限调整。"
        if revision > 1:
            answer = "库存或制度已变化，需重新审批。" + answer
        return {"proposal": rec, "revision": revision, "status": "approval", "answer": answer, "steps": steps}
