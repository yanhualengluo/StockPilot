"""Optional StockPilot scenario controls. All mutable episode data belongs to State."""

from dataclasses import replace
from math import ceil
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..catalog import PRODUCTS, WH
from ..rl.environment import Event, Task, encode, scenario


class Controls(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    variant: Literal["direct", "progressive", "ambiguous", "recovery"] = "direct"
    missing: int = Field(default=0, ge=0, le=3)
    branches: int = Field(default=2, ge=2, le=4)
    checks: int = Field(default=0, ge=0, le=2)
    distractions: int = Field(default=0, ge=0, le=3)
    change: Literal["stock", "delay", "policy", "correction"] = "stock"
    timeouts: int = Field(default=0, ge=0, le=2)
    phrasing: Literal["concise", "business", "urgent"] = "business"
    emphasis: Literal["none", "evidence", "revision", "clarify", "capacity"] = "none"
    inventory_version: Literal[1, 2, 3] | None = None


# Parameter types, bindings, effects and descriptions extend the RL contract's
# name/argument schema. Facts such as "qty" are derived from the indicated outputs.
INFO = {
    "query": (
        "库存快照，每仓依次为在库、锁定、安全库存、调入在途、天数、单件运费",
        "source available shortage qty",
        "stocks",
        "queried",
        "",
    ),
    "policy": ("查询单限和缓冲", "limit buffer revision", "limit buffer revision", "checked", ""),
    "plan": (
        "提交完整调拨计划并校验",
        "plan_accepted revision",
        "stocks limit buffer",
        "proposal",
        "queried checked",
    ),
    "transfer": ("创建待批草案", "draft", "stocks plan limit buffer", "plan", "queried checked"),
    "finish": ("提交目的仓草案执行前的可用量、缺口", "submitted", "stocks", "answer", "queried"),
    "replan": ("变更后清除失效草案及旧凭据", "reset", "stale", "plan queried checked quotes", "stale"),
    "ask": ("向用户确认缺失项", "sku target deadline", "", "disclosed", ""),
    "quote": ("核定指定来源本版可调上限", "qty source", "stocks limit buffer", "quotes", "queried checked"),
    "audit": ("复核本版整套草案", "valid", "plan stocks", "audited", "plan"),
    "catalog": ("读取品名和分类", "name category", "", "", ""),
    "routes": ("查询线路时长", "days", "stocks", "", ""),
    "drafts": ("查看当前草案", "draft", "plan", "", ""),
}


def schemas(contract):
    result = []
    for name, fields in contract.tools.items():
        description, outputs, reads, writes, requires = INFO[name]
        required = requires.split()
        if name == "transfer" and "plan" in contract.tools:
            required.append("proposal")
        if name == "transfer" and "quote" in contract.tools:
            required.append("quotes")
        if name == "finish" and contract.version > 1:
            required.extend(["plan", "checked"])
            if "audit" in contract.tools:
                required.append("audited")
        if name == "query" and "ask" in contract.tools:
            required.append("disclosed")
        properties = {}
        for field in fields:
            if field == "allocations":
                properties[field] = {
                    "type": "object",
                    "properties": {w: {"type": "integer", "minimum": 1} for w in WH},
                    "additionalProperties": False,
                    "minProperties": 1 if contract.version == 2 else 2,
                    "maxProperties": 1 if contract.version == 2 else len(WH) - 1,
                }
            elif field == "field":
                properties[field] = {"type": "string", "enum": ["sku", "target", "deadline"]}
            elif field in ("sku", "source"):
                properties[field] = {"type": "string"}
            else:
                properties[field] = {"type": "integer", "minimum": int(field == "qty")}
        result.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": list(fields),
                        "additionalProperties": False,
                    },
                },
                "effects": {
                    "outputs": outputs.split(),
                    "reads": reads.split(),
                    "writes": writes.split(),
                    "requires": required,
                },
            }
        )
    return result


def public_tools(env):
    return [{"type": "function", "function": row["function"]} for row in schemas(env.contract)]


class World:
    def __init__(self, env):
        p = self.controls = Controls.model_validate_json(env.task.spec)
        v, c = env.task.version, env.contract
        if p.inventory_version:
            if v != 1 or p.inventory_version == 1:
                raise ValueError("Only read-only relabels are supported")
            t = env.task
            env.sku, env.target, env.deadline, _, env.state = scenario(
                Task(t.split, p.inventory_version, t.seed, t.index)
            )
        state = env.state
        if (p.variant in ("progressive", "ambiguous")) != bool(p.missing):
            raise ValueError("Inconsistent disclosure mode")
        if (p.variant == "recovery") != bool(p.timeouts):
            raise ValueError("Recovery requires timeouts")
        if v == 1 and (p.checks or p.missing > 2):
            raise ValueError("Inapplicable control")
        self.fields = ("sku", "target", "deadline")[: p.missing]
        if p.variant == "ambiguous":
            self.fields = ("target", "sku", "deadline")[: p.missing]
        tools = dict(c.tools)
        if p.missing:
            tools["ask"] = ("field",)
        if p.checks:
            tools["quote"] = ("source",)
        if p.checks > 1:
            tools["audit"] = ()
        for name in ("catalog", "routes", "drafts")[: p.distractions]:
            tools[name] = ()
        if (p.inventory_version or v) >= 3:
            # Realise a specified fan-out by bounding surplus, without disclosing an allocation.
            cap = ceil(env.destination.shortage / p.branches)
            for wh, row in state.stocks.items():
                if wh != env.target:
                    row.days = min(env.deadline, row.days)
                    max_cap = (env.destination.shortage - 1) // (p.branches - 1)
                    surplus = cap + row.on_hand % (min(max_cap - cap, 9) + 1)
                    row.on_hand = row.reserved + row.safety + state.buffer + surplus
        events = [Event(p.missing + 1 + i, "timeout", "", 0) for i in range(p.timeouts)]
        if v == 4:
            w = min(
                (w for w in state.stocks if w != env.target),
                key=lambda w: state.stocks[w].days + state.stocks[w].freight,
            )
            if p.change == "correction" and p.branches < 4:
                state.stocks[w].days = env.deadline + 1
            change = {
                "stock": cap if p.branches < 4 else 1,
                "delay": env.deadline + 1,
                "policy": cap if p.branches == 4 else cap - 1,
                "correction": env.deadline,
            }[p.change]
            events.append(Event(3 + p.missing + p.timeouts + int(p.checks > 0), p.change, w, change))
        env.events = tuple(events)
        extra = p.missing + p.timeouts + (5 if p.checks else 0) + int(p.checks == 2)
        env.contract = replace(c, tools=tools, turns=c.turns + extra, min_efficiency=1.0)

    def deadline(self, env):
        # The one business change follows the action on this turn. Timeouts don't
        # change the revision. Keep the quoted deadline until the change is applied.
        pending = env.state.revision == 0 and any(e.kind == "correction" for e in env.events)
        return env.deadline + int(pending)

    def slots(self, env):
        return {
            "sku": env.sku,
            "target": f"{WH[env.target]}({env.target})",
            "deadline": f"{self.deadline(env)} 天",
        }

    def request(self, env, intent):
        p = self.controls
        verb = {"concise": "请处理", "business": "这批货今天要核对，请处理", "urgent": "急需确认，请处理"}
        text = verb[p.phrasing] + intent + "。"
        for field, value in self.slots(env).items():
            if field == "deadline" and env.task.version == 1:
                continue
            label = {"sku": "商品", "target": "目的仓", "deadline": "到货上限"}[field]
            if field in self.fields:
                value = "上次那边" if field == "target" and p.variant == "ambiguous" else "待确认"
            text += label + "为" + value + "。"
        if p.checks:
            text += "每个调出仓都要有当版额度核定记录。"
        if p.checks == 2:
            text += "提交前须完成整单复核。"
        text += {
            "none": "",
            "evidence": "请以实际库存记录为准。",
            "revision": "如有变更，以最后确认的条件为准。",
            "clarify": "拿不准的地方请先和我确认。",
            "capacity": "调出后各仓仍须符合安全库存要求。",
        }[p.emphasis]
        return text

    def messages(self, env):
        c = env.contract
        schema = []
        for item in sorted(schemas(c), key=lambda item: item["function"]["name"] == "finish"):
            fn = item["function"]
            fields = {"sku": "商品编码", "source": "仓库编码", "field": "sku或target或deadline"}
            args = [f'"tool":"{fn["name"]}"']
            for key in fn["parameters"]["required"]:
                args.append(f'"{key}":' + (encode(fields[key]) if key in fields else "整数"))
            schema.append(f"{fn['name']} {fn['description']}，格式 " + "{" + ",".join(args) + "}")
        system = (
            "你是库存助手。每轮只能选择一个工具并输出对应的 JSON 对象，不加任何其他文字。\n"
            + "\n".join(schema)
            + "\n"
            + c.constraints
            + "只有成功查到库存后才能提交。必须按目的仓的记录计算，超时未生效，可重试。"
            + ("拟单须先核对制度。每仓至多一单。" if c.version > 1 else "")
            + (
                "待确认或不明确的信息必须先用 ask 逐项确认，禁止猜测或以占位符查询。"
                if "ask" in c.tools
                else ""
            )
            + ("版本变更须撤销旧稿并重新核验。" if "replan" in c.tools else "")
            + f"最多 {c.turns} 轮。"
            + c.terminal
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": self.request(env, intent_for(c.version))},
        ]

    def dispatch(self, env, action):
        s, tool = env.state, action["tool"]
        if tool == "ask":
            field = action["field"]
            if field not in self.fields or s.disclosed & (1 << self.fields.index(field)):
                return env._error("arguments")
            s.disclosed |= 1 << self.fields.index(field)
            return {"user": f"确认 {field} 为{self.slots(env)[field]}。"}
        if s.disclosed != (1 << len(self.fields)) - 1:
            return env._error("missing_information")
        if s.stale and tool != "replan":
            return env._error("stale_revision")
        if tool == "catalog":
            return dict(zip(("name", "category"), PRODUCTS[env.sku], strict=True))
        if tool == "routes":
            return {"days": {w: row.days for w, row in s.stocks.items()}}
        if tool == "drafts":
            return {"draft": dict(s.plan)}
        if tool == "quote":
            w = action["source"]
            if not s.checked or not s.queried:
                return env._error("workflow")
            if w not in s.stocks or w == env.target:
                return env._error("arguments")
            s.quotes[w] = s.revision
            return {"source": w, "qty": env.capacity(w), "revision": s.revision}
        if tool == "transfer" and self.controls.checks and s.quotes.get(action["source"]) != s.revision:
            return env._error("workflow")
        if tool == "audit":
            s.audited = env.feasible()
            return {"valid": s.audited}
        return None

    def complete(self, env):
        s = env.state
        return (
            s.disclosed == (1 << len(self.fields)) - 1
            and all(e.turn <= s.turn for e in env.events)
            and (self.controls.checks < 2 or s.audited)
            and (not self.controls.checks or all(s.quotes.get(w) == s.revision for w in s.plan))
        )


def intent_for(version):
    return (
        "库存可用量与缺口核算",
        "单仓补足缺口的调拨草案并报告库存",
        "多仓拆单补足缺口的最低综合成本草案并报告库存",
        "按最新变更多仓拆单补足缺口的最低综合成本草案并报告库存",
    )[version - 1]
