"""Read-only deadline estimates for one SKU and one destination."""

import csv
import io
import re
from datetime import UTC, datetime, timedelta

from .operations import source_rank
from .policy import edition

COLUMNS = ("方向", "SKU", "仓库", "区域", "可用", "安全库存", "在途", "到货小时")


def parse_sheet(text):
    reader = csv.reader(io.StringIO(text.lstrip("\ufeff")), strict=True)
    rows, hours, target = [], {}, None
    try:
        if next(reader, []) != list(COLUMNS):
            raise ValueError("请使用模板的列名和顺序，文件另存为 UTF-8 CSV。")
        for line in reader:
            if not line:
                continue
            n = reader.line_num
            if len(rows) >= 200 or len(line) != len(COLUMNS):
                raise ValueError(f"第 {n} 行格式有误，限 200 个仓库，每行 8 列。")
            direction, sku, wh, region, available, safety, incoming, eta = [s.strip() for s in line]
            if direction not in ("调入", "调出"):
                raise ValueError(f"第 {n} 行方向应为调入或调出。")
            if not all(re.fullmatch(r"[\w.][\w. /()-]{0,63}", s) for s in (sku, wh, region)):
                raise ValueError(f"第 {n} 行的 SKU、仓库或区域为空，或含不支持的字符。")
            if rows and rows[0]["sku"] != sku:
                raise ValueError("请每次只试算一种 SKU。")
            if wh in hours:
                raise ValueError(f"第 {n} 行仓库重复，不能重复分配。")
            if direction == "调入":
                if target:
                    raise ValueError("每次仅支持一个调入仓。")
                target = wh
            if not all(re.fullmatch(r"[0-9]{1,9}", s) for s in (available, safety, incoming)):
                raise ValueError(f"第 {n} 行的可用、安全库存和在途须为非负整数。")
            if eta and not re.fullmatch(r"[0-9]{1,4}", eta):
                raise ValueError(f"第 {n} 行到货小时须为 0 至 9999 的整数，未知请留空。")
            hours[wh] = int(eta) if eta else None
            free, floor, transit = int(available), int(safety), int(incoming)
            rows.append(
                {
                    "sku": sku,
                    "wh": wh,
                    "warehouse": wh,
                    "region": region,
                    "available": free,
                    "safety": floor,
                    "incoming": transit,
                    "surplus": max(0, free - floor),
                    "shortage": max(0, floor - free - transit),
                }
            )
    except csv.Error as exc:
        raise ValueError(f"第 {reader.line_num} 行 CSV 格式有误。") from exc
    if not target or len(rows) < 2:
        raise ValueError("请提供一个调入仓和至少一个调出仓。")
    return rows, target, hours


def estimate(rows, target, hours, deadline):
    policy = edition()
    if not policy:
        raise ValueError("未找到生效的调拨规则。")
    warehouses = {row["wh"]: row for row in rows}
    dest = warehouses.get(target)
    if not dest or hours.keys() - warehouses.keys():
        raise ValueError("商品或仓库不存在，请核对库存。")

    # Unverified inbound shipments still consume the booking allowance.
    def on_time(wh):
        return hours.get(wh) is not None and hours[wh] <= deadline

    inbound = dest["incoming"] if on_time(target) else 0
    gap = max(0, dest["safety"] - dest["available"] - inbound)
    remaining = dest["shortage"]
    options = [r for r in rows if r["wh"] != target]
    baseline = max((source_rank(r, dest, remaining, policy) for r in options), default=None)
    sources = []

    def rank(row):
        qty, local, capacity, wh = source_rank(row, dest, remaining, policy)
        return on_time(wh), qty, local, capacity, wh

    # Re-rank against the residual request, using each source at most once.
    while options:
        row = max(options, key=rank)
        options.remove(row)
        timely, qty, _, capacity, wh = rank(row)
        if not capacity:
            reason = "需保留安全库存和缓冲"
        elif hours.get(wh) is None:
            reason = "待核实到货时间"
        elif not timely:
            reason = "超过到货期限"
        elif not remaining:
            reason = "已无可申请缺口"
        else:
            reason = "建议调出"
        allocated = qty if timely else 0
        remaining -= allocated
        sources.append(
            {
                "wh": wh,
                "warehouse": row["warehouse"],
                "capacity": capacity,
                "hours": hours.get(wh),
                "qty": allocated,
                "reason": reason,
                "available": row["available"],
                "safety": row["safety"],
            }
        )
    allocated = dest["shortage"] - remaining
    return {
        "sku": dest["sku"],
        "target": dest["warehouse"],
        "deadline": deadline,
        "due": (datetime.now(UTC) + timedelta(hours=deadline)).isoformat(),
        "policy": policy["version"],
        "limit": policy["limit"],
        "buffer": policy["buffer"],
        "shortage": dest["shortage"],
        "gap": gap,
        "inbound": inbound,
        "unverified": dest["incoming"] - inbound,
        "allocated": allocated,
        "uncovered": gap - allocated,
        "sources": sources,
        "single": baseline[0] if baseline and on_time(baseline[3]) else 0,
        "single_source": warehouses[baseline[3]]["warehouse"] if baseline and baseline[0] else None,
    }
