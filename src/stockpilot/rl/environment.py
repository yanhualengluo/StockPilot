"""Deterministic, replayable stock and transport decisions under the StockPilot SOP."""

import hashlib
import json
import random
from copy import deepcopy
from dataclasses import asdict, dataclass, field

from ..catalog import PRODUCTS, WH
from ..policy import EDITIONS
from .prompts import system_prompt

PLANNER_PROTOCOL = "stockpilot.plan.v1"


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class Contract:
    version: int
    tools: dict[str, tuple[str, ...]]
    constraints: str
    skill: str
    workflow: str
    turns: int
    rewards: tuple[str, ...]
    min_efficiency: float = 0.9
    terminal: str = "finish 提交最终结果后终止，耗尽轮数未提交视作失败。"


def contract(version: int, plan_first=False) -> Contract:
    if version not in range(1, 5):
        raise ValueError(version)
    tools = {"query": ("sku",), "finish": ("available", "shortage")}
    constraints = "可用=在库-锁定，缺口=max(0,安全库存-可用-调入在途)。"
    workflow = "查询库存并报告目的仓可用量和缺口。"
    terms = ["completion", "tool", "arguments", "evidence", "calls"]
    if version >= 2:
        tools.update(policy=(), transfer=("source", "qty"))
        constraints += (
            "调拨后源仓可用量须保留安全库存和制度缓冲。每仓一单，正整数，不超单限、缺口和时限。"
            "草案待审批，不改变实物库存。"
        )
        workflow = "先查库存和制度，再用 transfer 逐笔拟单补足缺口。finish 报告草案执行前目的仓可用量和缺口。"
        terms.append("constraints")
    if version >= 3:
        constraints += "至少两仓拆单，在到货时限内使总运费加时效成本最小，每件时效成本为运输天数。"
        terms.append("efficiency")
    elif version == 2:
        constraints += "只用一个源仓。"
    if version == 4:
        tools["replan"] = ()
        workflow += "收到变更后用 replan 撤销全部旧草案，重新核验库存和制度，再制定新方案。"
        terms.append("recovery")
    turns = (4, 6, 8, 12)[version - 1]
    if plan_first and version >= 2:
        tools["plan"] = ("available", "shortage", "allocations")
        workflow = (
            "先查库存和制度。用 plan 一次列出目的仓原可用量、缺口和各源仓调拨量。"
            "allocations 的键是源仓编码，值是正整数，合计须等于缺口。"
            "按通过校验的计划逐仓调用 transfer，全部拟单后再 finish，报告数值须与 plan 一致。"
            "校验失败时自行修正，已拟单部分不可改。"
        )
        if version == 4:
            workflow += "变更后用 replan 清空草案，重新查询库存和制度，再提交新计划。"
        turns = {2: 8, 3: 10, 4: 16}[version]
    return Contract(
        version,
        tools,
        constraints,
        ("缺货核算", "单仓调拨", "联合供货", "动态重规划")[version - 1],
        workflow,
        turns,
        tuple(terms),
    )


@dataclass(frozen=True)
class Task:
    split: str
    version: int
    seed: int
    index: int
    spec: str = ""
    plan_first: bool = False
    prompt: str = "basic"

    @property
    def key(self):
        base = f"{self.split}-V{self.version}-{self.seed}-{self.index}"
        if self.plan_first:
            base += "-plan"
        return base + ("-" + hashlib.sha256(self.spec.encode()).hexdigest()[:16] if self.spec else "")


def scenario_task(cfg, split, version, seed, index):
    legacy = cfg.get("data") and cfg.get("data_protocol") != PLANNER_PROTOCOL
    if legacy and cfg.get("plan_first"):
        raise ValueError("Cannot disable explicit planning for a legacy or unbound release")
    planning = version >= 2 and cfg.get("plan_first", True) and not legacy
    style = "basic" if legacy else cfg.get("prompt", "basic")
    return Task(split, version, seed, index, plan_first=planning, prompt=style)


@dataclass
class Stock:
    on_hand: int
    reserved: int
    safety: int
    incoming: int
    days: int
    freight: int

    @property
    def available(self):
        return self.on_hand - self.reserved

    @property
    def shortage(self):
        return max(0, self.safety - self.available - self.incoming)


@dataclass(frozen=True)
class Event:
    turn: int
    kind: str
    wh: str
    value: int


@dataclass
class State:
    stocks: dict[str, Stock]
    limit: int
    buffer: int
    revision: int = 0
    turn: int = 0
    queried: bool = False
    checked: bool = False
    stale: bool = False
    recovered: bool = False
    plan: dict[str, int] = field(default_factory=dict)
    proposal: dict | None = None
    answer: dict | None = None
    errors: list[str] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)
    disclosed: int = 0
    quotes: dict[str, int] = field(default_factory=dict)
    audited: bool = False


def scenario(task):
    # Partition by product, before generating queries, demonstrations or audit cases.
    products = list(PRODUCTS)
    universe = {"train": products[:-4], "dev": products[-4:-2], "eval": products[-2:]}
    # Variants share a family seed, even when the interaction contract differs.
    rng = random.Random(Task(task.split, task.version, task.seed, task.index).key)
    sku = rng.choice(universe[task.split])
    target, *sources = rng.sample(list(WH), len(WH))
    edition = EDITIONS[-1]
    version = task.version
    gap = rng.randint(70, 92) if version >= 3 else rng.randint(12, 56)
    if version == 1 and task.index % 4 == 0:
        gap = -rng.randint(0, 35)
    incoming = rng.randint(0, 12)
    safety = rng.randint(110, 160)
    locked = rng.randint(0, 30)
    stocks = {target: Stock(safety - gap - incoming + locked, locked, safety, incoming, 0, 0)}
    deadline = rng.randint(3, 6)
    for i, wh in enumerate(sources):
        # Even after one route fails, at least two routes can jointly meet demand.
        capacity = rng.randint(48, 65) if version >= 3 else rng.randint(5, 110)
        if version == 2 and i == 0:
            capacity = rng.randint(gap, 120)
        floor, locked = rng.randint(60, 125), rng.randint(0, 35)
        days = rng.randint(1, deadline if i < 3 else deadline + 2)
        stocks[wh] = Stock(
            floor + locked + edition["buffer"] + capacity,
            locked,
            floor,
            rng.randint(0, 20),
            days,
            rng.randint(1, 9),
        )
    events = ()
    if version == 4:
        kind = ("stock", "delay", "policy")[task.index % 3]
        wh = min(sources[:3], key=lambda w: stocks[w].days + stocks[w].freight)
        value = {"stock": rng.randint(50, 80), "delay": deadline + 2, "policy": rng.randint(32, 43)}[kind]
        events = (Event(rng.randint(3, 4), kind, wh, value),)
    return sku, target, deadline, events, State(stocks, edition["limit"], edition["buffer"])


def parse(raw: str):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate key")
        return result

    try:
        action = json.loads(raw, object_pairs_hook=unique)
        encode(action).encode("utf-8")  # Reject non-finite numbers and unpaired surrogates.
    except (ValueError, RecursionError):
        return {}
    if not isinstance(action, dict) or type(action.get("tool")) is not str:
        return {}
    return action


class Environment:
    def __init__(self, task: Task):
        self.task = task
        if task.plan_first and (task.spec or task.version < 2):
            raise ValueError("Explicit planning requires a built-in transfer scenario")
        self.contract = contract(task.version, task.plan_first)
        self.sku, self.target, self.deadline, self.events, self.state = scenario(task)
        self.world = None
        if task.spec:
            from ..synthesis.world import World

            self.world = World(self)

    @property
    def done(self):
        return self.state.answer is not None or self.state.turn >= self.contract.turns

    @property
    def destination(self):
        return self.state.stocks[self.target]

    def messages(self):
        if self.world:
            return self.world.messages(self)
        c = self.contract

        instruction = system_prompt(c, self.task.prompt)
        request = f"为{WH[self.target]}({self.target})的 {self.sku} 执行{c.skill}。"
        if c.version > 1:
            request += f"到货不超过 {self.deadline} 天。"
        return [{"role": "system", "content": instruction}, {"role": "user", "content": request}]

    def snapshot(self):
        return deepcopy(self.state)

    def restore(self, snapshot: State):
        self.state = deepcopy(snapshot)

    def capacity(self, wh):
        s = self.state
        deadline = self.world.deadline(self) if self.world else self.deadline
        if wh == self.target or wh not in s.stocks or s.stocks[wh].days > deadline:
            return 0
        row = s.stocks[wh]
        return max(0, min(s.limit, row.available - row.safety - s.buffer))

    def feasible(self):
        s = self.state
        if self.task.version == 1:
            return not s.plan
        return (
            not s.stale
            and s.checked
            and s.queried
            and (not self.task.plan_first or (s.proposal is not None and s.plan == s.proposal["allocations"]))
            and (len(s.plan) == 1 if self.task.version == 2 else len(s.plan) >= 2)
            and sum(s.plan.values()) == self.destination.shortage
            and all(0 < qty <= self.capacity(w) for w, qty in s.plan.items())
        )

    def _error(self, code):
        self.state.errors.append(code)
        return {"error": code}

    def _propose(self, action):
        """Only accept model-authored plans. A rejection reveals no corrected answer."""
        s = self.state
        rows = action["allocations"]
        if not rows or any(type(qty) is not int or qty <= 0 for qty in rows.values()):
            return self._error("invalid_quantities")
        if self.task.version == 2 and len(rows) != 1:
            return self._error("single_source_required")
        if self.task.version >= 3 and len(rows) < 2:
            return self._error("multiple_sources_required")
        if sum(rows.values()) != action["shortage"]:
            return self._error("plan_total_mismatch")
        if (
            action["available"] != self.destination.available
            or action["shortage"] != self.destination.shortage
        ):
            return self._error("inventory_calculation_mismatch")
        if any(rows.get(w) != qty for w, qty in s.plan.items()):
            return self._error("existing_draft_conflict")
        for wh, qty in rows.items():
            if wh not in s.stocks or wh == self.target:
                return self._error("invalid_source")
            if s.stocks[wh].days > self.deadline:
                return self._error("deadline_exceeded")
            if qty > s.limit:
                return self._error("limit_exceeded")
            if qty > self.capacity(wh):
                return self._error("insufficient_capacity")
        s.proposal = deepcopy(action)
        return {"plan_accepted": True, "revision": s.revision}

    def _execute(self, action):
        s = self.state
        tool = action.get("tool")
        if tool not in self.contract.tools:
            return self._error("unknown_tool")
        fields = self.contract.tools[tool]
        types = {"sku": str, "source": str, "field": str, "allocations": dict}
        if set(action) != {"tool", *fields} or any(type(action[f]) is not types.get(f, int) for f in fields):
            return self._error("arguments")
        if self.world:
            result = self.world.dispatch(self, action)
            if result is not None:
                return result
        if tool == "finish":
            if self.task.plan_first:
                if s.stale:
                    return self._error("stale_revision")
                if not self.feasible():
                    return self._error("draft_incomplete")
                if any(action[f] != s.proposal[f] for f in fields):
                    return self._error("report_plan_mismatch")
            s.answer = {f: action[f] for f in fields}
            return {"submitted": True}
        if tool == "replan":
            if not s.stale:
                return self._error("workflow")
            s.plan.clear()
            s.proposal = None
            s.quotes.clear()
            s.audited = False
            s.stale = s.checked = s.queried = False
            s.recovered = True
            return {"reset": True}
        if s.stale:
            return self._error("stale_revision")
        if tool == "query":
            if action["sku"] != self.sku:
                return self._error("arguments")
            s.queried = True
            return {w: list(asdict(v).values()) for w, v in sorted(s.stocks.items())}
        if tool == "policy":
            s.checked = True
            return {"limit": s.limit, "buffer": s.buffer, "revision": s.revision}
        if not s.queried or not s.checked:
            return self._error("workflow")
        if tool == "plan":
            return self._propose(action)
        wh, qty = action["source"], action["qty"]
        if self.task.plan_first:
            if s.proposal is None:
                return self._error("plan_required")
            if s.proposal["allocations"].get(wh) != qty:
                return self._error("transfer_plan_mismatch")
        if (
            wh in s.plan
            or not 0 < qty <= self.capacity(wh)
            or sum(s.plan.values()) + qty > self.destination.shortage
            or (self.task.version == 2 and s.plan)
        ):
            return self._error("constraint")
        s.plan[wh] = qty
        s.audited = False
        return {"draft": dict(s.plan)}

    def step(self, raw: str):
        if self.done:
            raise ValueError("Action after termination")
        s = self.state
        action = parse(raw)
        s.calls.append(action.get("tool", ""))
        s.turn += 1
        timeout = next((e for e in self.events if e.turn == s.turn and e.kind == "timeout"), None)
        result = {"error": "timeout"} if timeout else self._execute(action)
        for event in self.events:
            if event.turn != s.turn:
                continue
            if event.kind == "timeout":
                result["event"] = asdict(event)
                continue
            if event.kind == "correction":
                result["user"] = f"更正，到货期限改为 {event.value} 天，请按新时限处理。"
            elif event.kind == "policy":
                s.limit = event.value
            elif event.kind == "delay":
                s.stocks[event.wh].days = event.value
            elif event.kind == "stock":
                s.stocks[event.wh].on_hand -= event.value
            else:
                raise ValueError(event.kind)
            s.revision += 1
            s.proposal = None
            s.stale = True
            s.queried = s.checked = s.recovered = False
            result["event"] = asdict(event)
        return result


@dataclass
class Trace:
    task: Task
    actions: list[str]
    observations: list[dict]
    entropy: list[float] = field(default_factory=list)

    @classmethod
    def load(cls, row):
        return cls(**{**row, "task": Task(**row["task"])})

    def replay(self):
        env = Environment(self.task)
        for action, observation in zip(self.actions, self.observations, strict=True):
            if encode(env.step(action)) != encode(observation):
                raise ValueError(f"Observation drift on {self.task.key}")
        if not env.done:
            raise ValueError("Incomplete trajectory")
        return env


def execute(task, actions):
    env = Environment(task)
    observations = [env.step(raw) for raw in actions]
    return Trace(task, actions, observations)
