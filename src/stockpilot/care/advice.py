"""Read-only GRPO suggestions with optional approval-rule checks."""

import json
import os
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile

from . import cases
from .catalog import day
from .retrieval import rule
from .simulation import ACTIONS, Episode, Task

DEFAULT_STRATEGY = "grpo"


@lru_cache(maxsize=1)
def policy():
    bundle = json.loads(Path(__file__).with_name("care_actions.json").read_text())
    path = Path(os.getenv("CARE_RL_CACHE", ".runtime/care-rl.npz"))
    if not path.is_file():
        return "export", bundle["actions"]
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        if data["sha256"].item() != bundle["sha256"]:
            raise ValueError("策略缓存和发布版本不一致")
        hidden, base, a, b = (data[k] for k in ("hidden", "base", "a", "b"))
        states = {s: i for i, s in enumerate(data["states"].tolist())}

    def predict(observation, legal):
        # Frozen Qwen features are shared. Score the legal actions using the rank-8 GRPO weights.
        i = states[observation]
        scores = base[i] + b @ (a @ hidden[i])
        if not np.isfinite(scores).all():
            raise ValueError("动作得分无效")
        return max(legal, key=scores.__getitem__)

    return "adapter", predict


def advise(task, read=None):
    source, actor = policy()
    episode = Episode(task)
    while not episode.done:
        state = episode.observe()
        if source == "adapter":
            action = actor(state, episode.legal())
        else:
            action = ACTIONS.index(actor[state])
        if read and action < 5 and action in episode.legal():
            episode.task = read(action, episode.task)
        episode.step(action)
    steps = [ACTIONS[i] for i in episode.actions if i < 5]
    if not episode.success:
        return {"source": source, "steps": steps, "recommendation": "转人工", "blocked": True}
    return {
        "source": source,
        "steps": steps,
        "recommendation": ACTIONS[episode.actions[-1]],
        "blocked": False,
    }


def preview(c, key, revision, code, claimed, strategy=DEFAULT_STRATEGY):
    ticket = cases.one(c, "cases", "id", key)
    if revision != ticket["revision"] or ticket["status"] not in ("clarify", "waiting", "manual", "review"):
        cases.conflict("工单已更新或已结束，请刷新后再核对")
    if ticket["status"] == "review" and (code, claimed) != (ticket["code"], ticket["claimed"]):
        cases.conflict("请按当前待审方案核对")
    ref = ticket["ref"]
    if strategy == "rules":
        state, reason, plan = cases.inspect(c, ref, code, claimed, day(), lock=False)
        label = {"waiting": "等到货", "covered": "已有补发", "manual": "转人工"}
        return {
            "source": "rules",
            "steps": [],
            "recommendation": f"申请补{plan['qty']}件" if plan else label[state],
            "blocked": False,
            "reason": reason,
        }
    scope = c.execute(
        """SELECT p.category, b.pieces*l.units AS maximum
        FROM care.lines l JOIN care.products p USING(model,edition)
        JOIN care.bom b USING(model,edition) WHERE l.ref=%s AND b.code=%s""",
        (ref, code),
    ).fetchone()
    if not scope:
        raise ValueError("配件不属于订单中的商品版本")
    if not 1 <= claimed <= scope["maximum"]:
        raise ValueError(f"请核实数量，该订单最多应有 {scope['maximum']} 件")
    item = {"衣柜": "柜体", "柜体": "柜体", "书桌": "书桌"}.get(scope["category"])
    if not item or claimed > 2:
        raise ValueError("RL 仅支持衣柜、柜体或书桌累计申报 1 至 2 件")
    signed = None
    prior = stock = 0
    allowed = False

    def read(action, task):
        nonlocal signed, prior, stock, allowed
        if action == 0:
            signed = cases.one(c, "delivery", "ref", ref)["delivered"]
            return replace(task, signed=bool(signed))
        if action == 2:
            # Authorization has already validated the purchased SKU and quantity.
            expected = scope["maximum"]
            return replace(task, expected=expected if expected <= 2 else 4)
        if action == 3:
            prior = cases.replaced(c, ref, code)
            return replace(task, prior=min(prior, 2))
        if action == 4:
            date = signed or cases.one(c, "delivery", "ref", ref)["delivered"]
            terms = rule(c, date)
            allowed = bool(terms and 0 <= (day() - date).days <= terms["days"])
            stock = c.execute(
                "SELECT coalesce(max(available),0) AS n FROM care.stock WHERE code=%s", (code,)
            ).fetchone()["n"]
            return replace(task, stock=min(stock, 2), allowed=allowed)
        raise ValueError("非法核查动作")

    # Missing observations cannot pass Episode's required-read check.
    try:
        result = advise(Task(False, False, claimed, 0, 0, False, 0, item), read)
    except (KeyError, ValueError, OSError, IndexError, ImportError, BadZipFile):
        return {
            "source": "unavailable",
            "steps": [],
            "recommendation": "转人工",
            "blocked": True,
            "reason": "策略暂不可用，请按原流程核对。",
        }
    if result["blocked"]:
        reason = "策略与核查条件不符，已拦截。请人工复核。"
    elif not signed:
        reason = "还有包裹未签收，到齐后再核对配件。"
    elif prior >= claimed:
        reason = f"历史已补 {prior} 件，覆盖累计申报数量。"
    elif not allowed:
        reason = "签收日没有适用政策或已超期。"
    elif stock < claimed - prior:
        reason = "单仓可用库存不足，需确认补货或换货。"
    else:
        reason = f"已签收，在补发期内。累计申报 {claimed} 件，已补 {prior} 件，库存充足。"
    return {**result, "reason": reason}
