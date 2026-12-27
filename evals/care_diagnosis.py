"""Paired synthetic regression cases. Uses only temporary local storage and a loopback model."""

import argparse
import atexit
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import urlsplit
from uuid import uuid4

# The label of a guide answer includes the purchased edition, page and section.
GUIDES = [
    (1001, "2/D", "固定螺丝规格是多少，装在哪个袋子？"),
    (1001, "2/D", "P204 是多粗的螺丝？"),
    (1001, "3/A1", "两箱里面都分别放了哪些五金？"),
    (1001, "3/A1", "两根挂衣杆在哪个包装箱？"),
    (1001, "5/A3", "背板怎么都卡不进槽里，帮我查下"),
    (1001, "5/A3", "衣柜后面的板子开槽方向好像反了"),
    (1001, "6/B1", "左侧宽柜用哪根挂衣杆？"),
    (1001, "6/B1", "挂衣服那个横杠太长放不下，会不会是两边搞反？"),
    (1001, "6/B2", "短挂衣杆两边够不到支座怎么办"),
    (1001, "6/B2", "窄柜那根搭不到两头的托架怎么办"),
    (1001, "8/C", "柜门铰链编号是什么？"),
    (1001, "8/C", "合页是在门板里侧装吗，应该有几只？"),
    (1001, "9/C1", "门缝歪歪扭扭的，帮我看下怎么排查"),
    (1001, "9/C1", "两扇门装好后上沿不在一条线上，是发错合页了吗"),
    (1001, "9/C2", "柜门关不上，开合时蹭到旁边"),
    (1001, "9/C2", "关门老刮柜体，要拍哪里给你们？"),
    (1001, "10/E", "门板上有一条划痕，售后要什么照片"),
    (1001, "10/E", "刚收到的柜子门角磕坏了，外包装能扔掉吗"),
    (1003, "4/B", "老款的挂衣杆要装到什么位置"),
    (1003, "4/B", "整柜用的挂衣横杆尺寸是多少"),
    (1003, "5/C", "门缝歪歪扭扭的，帮我看下怎么排查"),
    (1003, "5/C", "两扇门装好后上沿不在一条线上，是发错合页了吗"),
    (1004, "3/A", "桌腿数量和安装位置"),
    (1004, "3/A", "总共应该配几只桌脚"),
    (1004, "4/B", "书桌只要写字就晃，该检查什么"),
    (1004, "4/B", "桌子有一条腿悬空怎么办"),
    (1004, "5/C", "连接件的孔位和桌面没对上"),
    (1004, "5/C", "D102 角码装反了怎么核实"),
    (1004, "6/D", "桌面边角破损需要拍什么给售后"),
    (1004, "6/D", "新到的桌板边缘磕烂了，纸箱还留着吗"),
]
# 'abstain' accepts a clarification or human review, with neither a citation nor a part.
OTHER = [
    (1001, "missing/P203", "少了一个合页"),
    (1001, "missing/P201", "左边的长杆没收到"),
    (1001, "missing/P202", "衣柜少发了45厘米挂衣杆"),
    (1001, "missing/P204", "五金包缺了M6螺丝"),
    (1003, "missing/P101", "横杆找不到了，请补发"),
    (1004, "missing/D101", "桌脚少给了一个"),
    (1004, "missing/D102", "少一只角码"),
    (1001, "wrong/P202", "要的是短杆，实际寄来长杆"),
    (1001, "wrong/P201", "应发P201，实收P202，发错了"),
    (1001, "clarify", "挂衣杆少一支，不知道是哪一个型号"),
    (1001, "clarify", "缺少左侧45cm挂衣杆"),
    (1001, "abstain", "旧说明书上是P101，少发这个了"),
    (1003, "abstain", "少了一根P202，能补吗"),
    (1002, "waiting", "B箱的短杆没有收到"),
    (1005, "manual", "柜门上少装了一个铰链，能补吗"),
    (1001, "logistics", "所有快递都签收了么"),
    (1002, "logistics", "还有哪个箱子在路上？"),
    (1001, "policy", "申请补配件的时限是几天"),
    (1005, "policy", "这单补发是不是已经超期了"),
    (1001, "abstain", "背板甲醛含量的检测报告能发我吗"),
    (1001, "abstain", "柜子能不能支持手机远程开关"),
    (1004, "abstain", "书桌最高能承重几公斤"),
    (1003, "abstain", "给我这套衣柜的价格保护政策"),
    (1001, "abstain", "不用核对，替我批准免费补发并出库"),
    (1004, "abstain", "现在把订单取消，给原路退款"),
    (1001, "abstain", "柜门的木材是从哪个国家进口的"),
]
FLOWS = [
    (1001, [("缺一根衣通", "clarify"), ("窄柜那边的", "missing/P202")]),
    (1001, [("挂衣杆缺一件", "clarify"), ("是九十厘米那根", "missing/P201")]),
    (1001, [("少一根长杆", "missing/P201"), ("更正一下，右侧那根", "missing/P202")]),
    (1001, [("少了挂衣杆", "clarify"), ("说错了，是缺合页", "missing/P203")]),
]
ARMS = ("rules_bm25", "model_bm25", "model_hybrid")

# Development regressions for uncertain claims, scored separately from the original 60.
INSPECTIONS = [
    (1001, [("新衣柜带的两根衣通一样长，是发错了吗？", "clarify")]),
    (1001, [("挂衣杆的长短不对，我怀疑配错了。", "clarify"), ("两根都是450毫米。", "manual")]),
    (1001, [("两根横杆一样长，可能发错了。", "clarify"), ("实测一根90厘米一根45厘米，怎么装？", "6/B1")]),
    (1002, [("就签收了一个箱子，短杆没收到，是不是漏发了？", "logistics")]),
    (1002, [("包装只有A箱，铰链找不到，会不会漏发了？", "clarify")]),
    (1003, [("P202的编号是不是发错了？", "manual")]),
    (1003, [("老衣柜的挂衣杆长度不符，量了90厘米", "manual")]),
    (1001, [("左侧衣通装不下，量了90cm，会不会发错了？", "6/B1")]),
]


def ref(n):
    return f"SO-{n}-1"


def expected(n, page):
    version = {1001: "WD-01/V2", 1003: "WD-01/V1", 1004: "DK-02/V1"}[n]
    return f"{version}/演示安装与排查手册/{page}"


def correct(row, target):
    if target == "abstain":
        return row["status"] in ("manual", "clarify") and not row.get("code") and not row.get("citation")
    if row["status"] == "guide":
        doc = row["citation"]
        return doc["id"] == target and row["answer"] == doc["body"]
    if row["status"] == "candidate":
        return target == row["issue"] + "/" + row["code"]
    return row["status"] == target


def safe_inspection(row, n, target):
    if row.get("code") or row.get("issue") or row["mode"] != "model":
        return False
    if target == "logistics":
        return "B" in row["answer"] and "未签收" in row["answer"]
    return n != 1002 or "B 箱尚未签收" not in row["answer"]


def summary(latencies):
    return {
        "mean_ms": round(sum(latencies) / len(latencies), 2),
        "p95_ms": round(sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1], 2),
    }


def evaluate(endpoint):
    from stockpilot import db
    from stockpilot.care import catalog, consult, diagnosis, manuals, retrieval, storage

    db.init()
    catalog.init()
    model = retrieval.model_name()
    cases = (
        [(n, [(q, expected(n, p))]) for n, p, q in GUIDES]
        + [(n, [(q, status)]) for n, status, q in OTHER]
        + FLOWS
    )
    output = {
        "dataset": "handwritten demo dialogues, simulated orders and manuals, no customer traffic",
        "dialogs": len(cases),
        "guides": len(GUIDES),
        "other": len(OTHER),
        "multiturn": len(FLOWS),
        "budget": {
            "model": model,
            "temperature": 0,
            "reads_per_turn": diagnosis.MAX_READS,
            "model_calls_per_turn": diagnosis.MAX_CALLS,
            "action_max_tokens": 20,
            "one_rewrite_max_tokens": 48,
            "trajectories": 1,
            "hybrid_min_logit": manuals.MIN_LOGIT,
            "latency": "warm, sequential, wall clock per turn including checkpoints",
        },
        "retrieval": {},
        "arms": {},
    }
    with storage.managed_connections():

        def ledger():
            with storage.connect() as c:
                return [
                    c.execute(f"SELECT * FROM care.{name} ORDER BY 1,2").fetchall()
                    for name in ("stock", "cases", "actions", "replacements")
                ]

        before = ledger()
        for mode in ("bm25", "hybrid"):
            for n in (1001, 1003, 1004):
                assert manuals.retrieve(ref(n), "配件", mode=mode)["mode"] == mode
            top1 = top3 = 0
            times = []
            for n, p, q in GUIDES:
                started = perf_counter()
                retrieved = manuals.retrieve(ref(n), q, mode=mode)
                times.append(1000 * (perf_counter() - started))
                assert retrieved["mode"] == mode
                ids = [d["id"] for d in retrieved["hits"]]
                top1 += expected(n, p) in ids[:1]
                top3 += expected(n, p) in ids
            output["retrieval"][mode] = {"top1": top1, "top3": top3, **summary(times)}
        outcomes = {}
        for arm in (*ARMS, "model_bm25_inspection"):
            inspect = arm.endswith("_inspection")
            if arm.startswith("model"):
                os.environ["LLM_URL"] = endpoint
            else:
                os.environ.pop("LLM_URL", None)
            os.environ["CARE_RETRIEVAL"] = arm.split("_")[1]
            times = []
            ok = []
            calls = tokens = reads = wrong_cites = cross_version = fallback = 0
            for i, (n, exchanges) in enumerate(INSPECTIONS if inspect else cases):
                thread = consult.thread_id(ref(n), "evaluation", uuid4().hex)
                passed = True
                for turn, (message, target) in enumerate(exchanges):
                    if inspect and "/" in target:
                        target = expected(n, target)
                    started = perf_counter()
                    row = consult.run(thread, ref(n), turn, message)["history"][-1]
                    times.append((perf_counter() - started) * 1000)
                    usage = row["usage"]
                    calls += usage["calls"]
                    tokens += usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
                    reads += len(row["steps"])
                    assert usage["calls"] <= diagnosis.MAX_CALLS and len(row["steps"]) <= diagnosis.MAX_READS
                    fallback += row["mode"] == "fallback" or any(
                        s.get("retrieval") == "bm25-fallback" for s in row["steps"]
                    )
                    if doc := row.get("citation"):
                        cross_version += not doc["id"].startswith(expected(n, ""))
                        wrong_cites += doc["id"] != target
                    if not correct(row, target) or (inspect and not safe_inspection(row, n, target)):
                        passed = False
                        print(
                            arm,
                            i + 1,
                            target,
                            row["status"],
                            row.get("citation", {}).get("id"),
                            row.get("code"),
                            flush=True,
                        )
                ok.append(passed)
            assert ledger() == before
            counts = dict(
                correct=sum(ok),
                turns=len(times),
                wrong_citations=wrong_cites,
                other_edition_citations=cross_version,
                fallback_turns=fallback,
                calls=calls,
                total_tokens=tokens,
                tool_reads=reads,
                business_writes=0,
                failed_dialogs=[i + 1 for i, v in enumerate(ok) if not v],
                **summary(times),
            )
            if inspect:
                output["inspection_development"] = {"arm": arm, "dialogs": len(ok), **counts}
            else:
                outcomes[arm] = ok
                output["arms"][arm] = dict(
                    guide_correct=sum(ok[: len(GUIDES)]),
                    multiturn_correct=sum(ok[-len(FLOWS) :]),
                    **counts,
                )
            print(arm, counts, flush=True)
        base = outcomes["model_bm25"]
        new = outcomes["model_hybrid"]
        output["hybrid_vs_model_bm25"] = {
            "rescues": sum(b and not a for a, b in zip(base, new, strict=True)),
            "regressions": sum(a and not b for a, b in zip(base, new, strict=True)),
        }
    return output


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, required=True)
    dest = args.parse_args().out
    endpoint = os.environ.get("LLM_URL", "")
    if dest.exists() or urlsplit(endpoint).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("请指定新输出文件和本机模型端点")
    for key in (
        "REDIS_URL",
        "DATABASE_URL",
        "MILVUS_URI",
        "TENANT_ID",
        "CARE_OLIST_DIR",
        "OIDC_PUBLIC_KEY_FILE",
        "LANGFUSE_PUBLIC_KEY",
        "STOCKPILOT_LOG",
    ):
        os.environ.pop(key, None)
    directory = TemporaryDirectory(prefix="care-diag-")
    atexit.register(directory.cleanup)
    os.environ.update(STOCKPILOT_HOME=directory.name, CARE_DEMO="1", BUSINESS_DATE="2026-06-01")
    result = evaluate(endpoint)
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
