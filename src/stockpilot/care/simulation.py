"""Partial observations for a read-only support agent. Actions never authorize shipment."""

import hashlib
import random
from dataclasses import dataclass

from .history import timelines

ACTIONS = (
    "查分包",
    "确认配件",
    "查清单",
    "查已补数量",
    "查期限与库存",
    "等到货",
    "已有补发",
    "转人工",
    "申请补1件",
    "申请补2件",
)
LETTERS = "ABCDEFGHIJ"
LIMIT = 6
PROMPT = (
    "售后客服，选一步操作，只答字母。A查包裹 B追问配件 C查清单 D查既往补发 E查期限和库存 "
    "F等包裹 G已有补发 H转人工 I申请补1 J申请补2。未到齐先等。到齐后确认型号并核对清单，"
    "超出清单转人工。申报数减已补数，已覆盖不再补。超期或库存不足转人工。所有结论要有查询依据。"
)


@dataclass(frozen=True)
class Task:
    ambiguous: bool
    signed: bool
    claimed: int
    expected: int
    prior: int
    allowed: bool
    stock: int
    item: str

    def outcome(self):
        if not self.signed:
            return 5
        if self.claimed > self.expected:
            return 7
        remaining = self.claimed - self.prior
        if remaining <= 0:
            return 6
        if not self.allowed or self.stock < remaining:
            return 7
        return 7 + remaining

    def facts(self):
        return (
            "全部签收" if self.signed else "仍有包裹在途",
            "客户已确认",
            f"清单{self.expected}件",
            f"已补{self.prior}件",
            f"{'有效' if self.allowed else '超期'}库存{self.stock}件",
        )


class Episode:
    def __init__(self, task):
        self.task = task
        self.read = {}
        self.actions = []
        self.done = False
        self.success = False

    def observe(self):
        t = self.task
        status = "配件不明" if t.ambiguous and 1 not in self.read else "配件明确"
        known = "，".join(self.read[k] for k in sorted(self.read)) or "待查"
        return f"{t.item}，{status}，申报{t.claimed}件。已知：{known}。下一步"

    def legal(self):
        available = [i for i in range(5) if i not in self.read]
        if not self.task.ambiguous:
            available.remove(1)
        elif 1 not in self.read:
            available = [i for i in available if i in (0, 1)]
        return available + list(range(5, 10))

    def step(self, action):
        if self.done or action not in self.legal():
            raise ValueError("非法动作")
        self.actions.append(action)
        if action < 5:
            self.read[action] = self.task.facts()[action]
        else:
            self.done = True
            t = self.task
            required = {0}
            if t.signed:
                required.add(2)
                if t.ambiguous:
                    required.add(1)
                if t.claimed <= t.expected:
                    required.add(3)
                    if t.claimed > t.prior:
                        required.add(4)
            self.success = required.issubset(self.read) and action == t.outcome()
        if len(self.actions) == LIMIT:
            self.done = True


def expert(t):
    e = Episode(t)
    e.step(0)
    if t.signed:
        if t.ambiguous:
            e.step(1)
        e.step(2)
        if t.claimed <= t.expected:
            e.step(3)
            if t.claimed > t.prior:
                e.step(4)
    e.step(t.outcome())
    assert e.success
    return e.actions


def split(path):
    groups = {"train": [], "dev": [], "test": []}
    seen = set()
    for row in timelines(path):
        if row.order in seen:
            continue
        seen.add(row.order)
        # Keep one line per order and all occurrences of its product in one split.
        key = int.from_bytes(hashlib.sha256(row.product.encode()).digest()[:4], "big") % 10
        target = "train" if key < 6 else "dev" if key < 8 else "test"
        r = random.Random(row.order + "care-2026")
        lag = (row.delivered - row.purchased).days
        # Contact starts either around the promised date or after receipt.
        offset = (row.expected - row.purchased).days if r.random() < 0.35 else lag + r.randint(-3, 37)
        expected = r.choice([1, 2, 4])
        groups[target].append(
            Task(
                r.random() < 0.4,
                offset >= lag,
                r.choice([1, 1, 2]),
                expected,
                r.choice([0, 0, 0, 1, 2]),
                offset - lag <= 30,
                r.choice([0, 1, 2, 4]),
                "书桌" if row.category == "office_furniture" else "柜体",
            )
        )
    for key, rows in groups.items():
        random.Random("care-v1-" + key).shuffle(rows)
    return groups
