"""One learned, quantity-conserving edit of an agent proposal per observed inventory revision."""

import json
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .environment import parse


@dataclass
class Moves:
    raw: str
    sources: list[str]
    quantities: np.ndarray
    features: torch.Tensor
    margins: torch.Tensor
    shipping: torch.Tensor

    def action(self, index):
        if not 0 <= index < len(self.quantities):
            raise IndexError(index)
        if index == 0:
            return self.raw
        proposal = parse(self.raw)
        proposal["allocations"] = {
            w: int(q) for w, q in zip(self.sources, self.quantities[index], strict=True) if q
        }
        return json.dumps(proposal, ensure_ascii=False, separators=(",", ":"))


def options(trace, raw, target, deadline, constraints=""):
    """Only the public request, model actions and past tool responses are available here."""
    proposal = parse(raw)
    if proposal.get("tool") != "plan" or set(proposal) != {"tool", "available", "shortage", "allocations"}:
        return None
    stocks = limits = None
    for prior, observation in zip(reversed(trace.actions), reversed(trace.observations), strict=True):
        if "event" in observation or "reset" in observation:
            break
        tool = parse(prior).get("tool")
        if tool in ("plan", "transfer"):
            return None
        if "error" in observation:
            continue
        if tool == "query" and stocks is None:
            stocks = observation
        if tool == "policy" and limits is None:
            limits = observation
    if not stocks or not limits or target not in stocks:
        return None
    alloc = proposal["allocations"]
    if (
        not isinstance(alloc, dict)
        or not alloc
        or any(w not in stocks or w == target or type(q) is not int or q <= 0 for w, q in alloc.items())
    ):
        return None
    # Preserve authored ordering. Every other observed source remains addressable.
    names = [*alloc, *(w for w in stocks if w != target and w not in alloc)]
    total = sum(alloc.values())
    if len(names) < 2 or total > sum(max(stocks[w][0], 0) for w in names) or total > 4096:
        return None
    count = len(names)
    before = np.array([alloc.get(w, 0) for w in names], dtype=np.int64)
    # KEEP, then all directed transfers of 1..q. No feasibility mask, sorting or tool preview.
    origin = np.repeat(np.arange(count), before)
    units = np.arange(1, total + 1) - np.repeat(before.cumsum() - before, before)
    i = np.repeat(origin, count - 1)
    j = (i + 1 + np.tile(np.arange(count - 1), total)) % count
    delta = np.repeat(units, count - 1)
    qty = np.tile(before, (1 + len(i), 1))
    rows = np.arange(1, len(qty))
    qty[rows, i] -= delta
    qty[rows, j] += delta

    # Relative local features generalize across units, products and warehouse labels.
    on_hand, locked, safety, _, days, price = np.array([stocks[w] for w in names], dtype=float).T
    inventory = on_hand - locked - safety - limits["buffer"]

    def slack(x):
        return np.sign(x) * np.log1p(np.abs(x))

    def endpoints(w):
        old, new = before[w], qty[rows, w]
        return [
            old / total,
            new / total,
            old == 0,
            new == 0,
            slack(inventory[w] - old),
            slack(inventory[w] - new),
            slack(limits["limit"] - old),
            slack(limits["limit"] - new),
            slack(deadline - days[w]),
            np.log1p(days[w]),
            np.log1p(price[w]),
        ]

    x = np.column_stack(
        [
            delta / total,
            np.log1p(delta),
            np.full(len(rows), len(alloc)),
            (qty[1:] > 0).sum(1),
            *endpoints(i),
            *endpoints(j),
        ]
    )

    # Symmetric pooling over *all* assigned sources, including unchanged rows and KEEP.
    # Continuous margins are measurements, never a hard feasibility mask.
    def minimum(values):
        return slack(np.where(qty > 0, values, np.inf).min(axis=1))

    margins = np.column_stack(
        [
            minimum(inventory - qty),
            minimum(limits["limit"] - qty),
            minimum(deadline - days),
            (qty > 0).sum(1),
            np.full(len(qty), len(alloc)),
        ]
    )
    # Two separate observed quantities. Their exchange rate is learned from actual quotes.
    shipping = qty @ np.column_stack([days, price]) / total
    if "总运费加时效成本" not in constraints:
        shipping.fill(0)
    return Moves(
        raw,
        names,
        qty,
        torch.as_tensor(x, dtype=torch.float32),
        torch.as_tensor(margins, dtype=torch.float32),
        torch.as_tensor(shipping, dtype=torch.float32),
    )


class AllocationPolicy(nn.Module):
    """A zero-initialized categorical policy over KEEP and all conserving edits.

    The same continuous inventory, order and delivery margins are observable
    for every action. No move is filtered, executed or labelled by this policy.
    """

    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(7))

    def log_probs(self, moves):
        # Saturation limits the influence of a single large deficit. No
        # prescribed signs or exchange rate between shipping time and price.
        margins = moves.margins[:, :3].clamp(max=0).tanh()
        single = moves.margins[:, 3] == 1
        priced = moves.shipping.sum(1) > 0
        sources = torch.stack((single & ~priced, single & priced), dim=1)
        x = torch.cat((margins, sources.float(), moves.shipping / 8), dim=1)
        return (x @ self.weights).log_softmax(0)

    @torch.no_grad()
    def choose(self, moves):
        return self.log_probs(moves).argmax().item()


class MovePolicy(nn.Module):
    """A shared categorical action policy. At initialization KEEP has half the mass."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(26, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.accept = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.accept[-1].weight)
        nn.init.zeros_(self.accept[-1].bias)

    def score(self, moves):
        logits = self.net(moves.features).flatten()
        scores = torch.cat((logits.new_zeros(1), logits - math.log(len(logits))))
        accepted = self.accept(moves.margins).flatten()
        return (scores + nn.functional.logsigmoid(accepted)).log_softmax(0), accepted

    def log_probs(self, moves):
        return self.score(moves)[0]

    @torch.no_grad()
    def choose(self, moves):
        return self.log_probs(moves).argmax().item()


class ValuePolicy(nn.Module):
    """Action values for accepted, economical moves. A tie deterministically preserves the proposal."""

    def __init__(self):
        super().__init__()
        self.accept = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 1))
        self.quote = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(self.quote.weight)
        nn.init.zeros_(self.accept[-1].weight)
        nn.init.zeros_(self.accept[-1].bias)

    def predict(self, moves):
        approval = self.accept(moves.margins).flatten()
        prices = nn.functional.softplus(self.quote(moves.shipping).flatten())
        return approval, prices * (moves.shipping.sum(1) > 0)

    def log_values(self, moves):
        approval, price = self.predict(moves)
        return nn.functional.logsigmoid(approval) - torch.log1p(price)

    def log_probs(self, moves):
        # A positive temperature preserves the greedy ordering at deployment.
        return (self.log_values(moves) / 0.1).log_softmax(0)

    @torch.no_grad()
    def choose(self, moves):
        return self.log_probs(moves).argmax().item()
