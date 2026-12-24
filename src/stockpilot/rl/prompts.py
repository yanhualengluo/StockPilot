"""Policy instructions depend only on the public capability contract."""

import json

STYLES = ("basic", "guided", "checklist")


def system_prompt(contract, style):
    def placeholder(key):
        if key == "allocations":
            return {"<源仓编码>": "<整数>"}
        return f"<{key}>" if key in ("sku", "source") else "<整数>"

    examples = [
        json.dumps(
            {"tool": name, **{k: placeholder(k) for k in fields}},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for name, fields in contract.tools.items()
    ]
    if style == "basic":
        form = "" if "plan" in contract.tools else "扁平"
        return (
            f'你是库存决策助手。每轮仅输出一个{form} JSON 对象，首字段 "tool" 为工具名，参数与它同级。'
            f"可选格式 {' 或 '.join(examples)}。替换占位符，整数不要加引号。不得增减字段。"
            "query 返回各仓 [在库,锁定,安全库存,调入在途,运输天数,每件运费]。"
            f"技能 {contract.skill}。{contract.constraints}{contract.workflow}最多 {contract.turns} 轮。{contract.terminal}"
        )

    tools = dict(zip(contract.tools, examples, strict=True))
    rows = [
        f"你是库存决策助手。任务为{contract.skill}，最多 {contract.turns} 轮。",
        '每轮仅输出一个 JSON 对象，首字段 "tool"。用实际值替换占位符，整数不加引号。等待工具返回，不得自拟结果。',
        "可用调用格式",
        *[
            tools[name]
            for name in ("query", "policy", "plan", "transfer", "replan", "finish")
            if name in tools
        ],
        "query 按仓返回 [在库,锁定,安全库存,调入在途,运输天数,每件运费]。",
        contract.constraints,
    ]
    if style == "guided":
        rows += ["执行步骤", contract.workflow]
        if "plan" in tools:
            rows.append(
                "只使用本轮查询结果。逐仓核对到货天数和可调上限。收到 error 后改正原因，不要重复相同的失败动作。"
            )
            if "replan" in tools:
                rows.append(
                    "event 优先于同一条回复中的计划确认或草案。旧计划失效，按新库存和制度重新核算，不能直接复用旧稿。"
                )
        rows.append(contract.terminal)
    elif style == "checklist":
        rows += [
            "核算｜先 query 商品。只取目的仓这一行算 available 和 shortage，调入在途只抵扣一次缺口。",
        ]
        if "plan" in tools:
            rows += [
                "选仓｜再查 policy。排除目的仓和超时仓。每个源仓最多调 min(limit, 在库-锁定-安全库存-buffer)，忽略非正上限。",
                (
                    "拆单｜按每件运费加运输天数从低到高分配，最后一仓只补剩余缺口。"
                    if contract.version >= 3
                    else "选一个上限能覆盖全部缺口的源仓，一次补足。"
                ),
                "计划｜plan 的 allocations 用源仓编码作键，数量作值。先核对合计等于 shortage，再提交完整计划。",
                "执行｜等 plan_accepted 后，按计划逐仓 transfer。核对 draft，已拟单的仓不能重复或改量。",
                "纠错｜error 代表该次未完成。算错时重核目的仓。超量或超时时改分配。纠正后重试，不重复失败动作。",
                "提交｜draft 与计划完全一致才 finish，沿用该计划的 available 和 shortage，不能用调拨后的数。",
            ]
            if "replan" in tools:
                rows.append(
                    "最高优先级｜收到 event 即使同时显示成功也先 replan。旧计划全部失效，重新 query 和 policy 后从头核算。"
                )
        else:
            rows.append(contract.workflow)
        rows.append(contract.terminal)
    else:
        raise ValueError(f"Unknown prompt style {style}")
    return "\n".join(rows)
