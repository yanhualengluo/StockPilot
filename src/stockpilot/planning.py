import os
import re

import httpx

from .db import PRODUCTS, WH
from .llm import complete
from .query import METRICS, Plan, functions, messages


def understand(q, previous=None):
    old = previous or {}
    q = q.strip()
    if not q:
        raise ValueError("请输入问题")
    text = q.upper()
    if re.search(r"(?:DROP|DELETE|UPDATE|INSERT|TRUNCATE)\s|删除数据|清空表", text):
        raise ValueError("问数仅支持只读库存指标")
    if re.search(r"利润|销售额|毛利|退货率|天气|价格|历史库存", q):
        raise ValueError("当前仅提供库存快照、调拨记录和制度查询")
    model = None
    if os.getenv("LLM_URL"):
        try:
            model = Plan(**complete(messages(q), functions()))
        except (ValueError, httpx.HTTPError, KeyError, TypeError):
            pass
    # A warehouse abbreviation must be a separate identifier, never part of a serial number.
    order_ref = re.search(r"TR-[A-Z0-9]+", text)
    whs = sorted(
        (
            (m.start(), k)
            for k, v in WH.items()
            if (m := re.search(v[:-1] + "(?!时间)仓?|" + r"(?<![A-Z0-9])" + k + r"(?![A-Z0-9])", text))
        )
    )
    regions = [r for r in ["华东", "华南", "华北", "西南"] if r in q]
    categories = [c for c in {x[1] for x in PRODUCTS.values()} if c in q]
    if len(regions) > 1 or len(categories) > 1:
        raise ValueError("请指定单一区域和品类，或按区域或品类分组查询")
    region = next(iter(regions), None)
    category = next(iter(categories), None)
    codes = re.findall(r"SKU[\s-]*(\d+)", text)
    skus = {f"SKU-{v}" for v in codes} | {k for k, (name, _) in PRODUCTS.items() if name in q}
    if len(skus) > 1:
        raise ValueError("当前一次仅支持指定一个 SKU")
    sku = next(iter(skus), None)
    if sku and sku not in PRODUCTS:
        raise ValueError("未找到指定的 SKU")
    if (
        not whs
        and re.search(r"[\u4e00-\u9fa5]{2}仓(?!库(?!存))", q)
        and not re.search("各仓|分仓|全仓|调出仓|目的仓|目标仓|跨仓|源仓|哪个仓|哪些仓|按仓|每个仓|各个仓", q)
    ):
        raise ValueError("未识别仓库，请使用杭州、上海、广州、北京或成都仓")
    group = next(
        (
            g
            for g, p in [
                ("category", "品类|类别|种类|类目"),
                ("warehouse", "各仓|分仓|每个仓|按仓|哪些仓|哪个仓|各个仓|仓库排名"),
                (
                    "product",
                    "各商品|按商品|按SKU|按 SKU|哪些商品|哪个商品|排行|TOP|最缺|最大|排名|哪些SKU|哪些 SKU",
                ),
                ("region", "按区域|各区域|分区"),
            ]
            if re.search(p, text)
        ),
        None,
    )
    metric = next(
        (
            k
            for k in ("safety", "surplus", "shortage", "incoming", "reserved", "on_hand", "available")
            if any(x in q for x in (METRICS[k][0] + "|" + METRICS[k][1]).split("|"))
        ),
        None,
    )
    if re.search("按区域|各区域", q):
        group = "region"
    if "最缺" in q:
        metric = "shortage"
    # An explicit order starts a new lookup. Preserve filters from this question only.
    follow = (
        not order_ref
        and bool(old)
        and bool(
            re.search("那|呢|再看|改为|换成|同样|继续|换到|它|这个|这些|按", q)
            or (not metric and (sku or whs))
        )
    )
    # A preview must never open an approval, even if the model selected transfer.
    preview = re.search(
        r"采购前|外采|采购量|够不够补|能调多少|能匀|可以调多少|需要买|还要买|还需买|要不要买|需要采购|还要采购|内调|内部.{0,8}(补|调|解决|消化)|"
        r"能否调|能不能调|调拨试算|只试算|(?:不|别|勿)(?:要|用|提交|生成|发起|直接|急着)?(?:申请|提单|下单|建单|发货|调拨|调货)",
        q,
    )
    if re.search(
        r"TR-[0-9A-F]{12}|调拨单.{0,6}(状态|进度|记录|列表)|调拨记录|调拨进度|签收了|发货了|调拨状态", text
    ):
        route = "status"
    elif re.search(
        r"制度|规定|政策|条款|规则|上限|口径|缓冲|怎么算|如何计算|如何审批|流程|定义|含义|旧版|最多|是什么意思",
        q,
    ):
        route = "policy"
    elif preview:
        route = "assess"
    elif re.search(r"调拨|调入|调出|补货建议|补货方案|申请补货|补货计划|调货|补货$|调到", q):
        route = "transfer"
    elif model and model.route in ("assess", "transfer") and (whs or sku) and not (metric or group):
        # An implicit request may trigger a read-only check, never an application.
        route = "assess"
    elif metric or group or sku or whs or follow or "库存" in q:
        route = "query"
    elif (
        model
        and model.route in ("query", "policy", "status")
        and re.search("仓|不足|积压|断货|备货|缺|入库|库存|库位", q)
    ):
        route = model.route
    else:
        raise ValueError("请说明要查的库存指标、制度或调拨需求")
    movement = route in ("assess", "transfer")
    if (region or category) and (movement or route == "status"):
        raise ValueError("调拨请使用具体仓库与 SKU，暂不支持区域或品类批量制单")
    if movement and re.search(r"(-|\d+\.)\d+\s*件", q):
        raise ValueError("申请数量应为正整数")
    if len(whs) > 2 or (len(whs) > 1 and not movement):
        raise ValueError("一次查询请指定单仓，或使用按仓库分组")
    target = whs[-1][1] if whs else None
    source = None
    if (
        movement
        and len(whs) == 1
        and (re.search(r"(?:从|由)\s*$", q[: whs[0][0]]) or re.search(r"仓调出", q))
    ):
        source = target
        target = None
    if len(whs) == 2:
        source = whs[0][1]
        if re.search("从|由", text[whs[0][0] + 2 : whs[1][0]]):
            target, source = source, target
        elif not re.search("从|到|给|至|向|→|调入", q):
            raise ValueError("请写明从哪个仓调至哪个仓")
    if follow or (movement and re.search("这个|该|它|上述|刚才|这批", q)):
        if not re.search("全仓|所有仓|全国|全部|各仓|按仓", q):
            target = target or old.get("wh")
        if not re.search("所有商品|全部|各商品|按商品", q):
            sku = sku or old.get("sku")
        if route == "query" and not re.search("全部|全国", q):
            if not whs and "各区域" not in q:
                region = region or old.get("region")
            if not skus and "各品类" not in q:
                category = category or old.get("category")
        metric = metric or old.get("metric")
        group = group or old.get("group")
    count = re.search(r"(\d+)\s*件", q)
    limit = re.search(r"(?:前|TOP)\s*(\d+)", text)
    fallback = model if model and model.route == route == "query" else None
    # A single fixed dimension has just one possible bucket. Keep explicit user
    # grouping, but never infer that bucket from a scope constraint alone.
    if not group and fallback:
        fixed = {"warehouse": target, "product": sku, "category": category, "region": region}
        group = "all" if fixed.get(fallback.group) else fallback.group
    plan = Plan(
        route=route,
        metric=metric or (fallback.metric if fallback else "available"),
        group=group or "all",
        sku=sku,
        wh=target,
        category=category,
        region=region,
        source=source,
        requested=int(count[1]) if count and movement else None,
        limit=min(int(limit[1]), 80) if limit else 20,
    )
    origin = "本地规则"
    if model:
        origin = (
            "Qwen3 + 约束校验"
            if model.route == route
            and (route != "query" or (model.metric, model.group) == (plan.metric, plan.group))
            else "规则纠正模型"
        )
    elif os.getenv("LLM_URL"):
        origin = "模型异常，规则接管"
    return plan, origin
