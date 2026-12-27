"""Reproducible local examples, kept out of an external database by default."""

from datetime import timedelta

from psycopg.types.json import Jsonb

from .catalog import Intake, day, ingest


def example_products():
    def part(code, name, aliases, description, qty, box, cost, **spec):
        return {
            "code": code,
            "spec": spec,
            "name": name,
            "aliases": aliases,
            "instruction": description,
            "pieces": qty,
            "box": box,
            "initial_stock": [
                {"warehouse": wh, "available": n, "unit_fen": cost, "freight_fen": f}
                for wh, n, f in [("杭州仓", 24, 600), ("广州仓", 48, 1200)]
            ],
        }

    a = {
        "model": "WD-01",
        "edition": "V2",
        "name": "白橡木双门衣柜",
        "category": "衣柜",
        "parts": [
            part(
                "P201",
                "长挂衣杆 · 90 cm",
                ["挂衣杆", "衣通", "挂衣服的铁棍", "长杆", "横杆"],
                "第 6 页 B1，固定在左侧宽柜上方，用于悬挂长衣。",
                1,
                "B",
                2600,
                length_mm=900,
                side="左",
                compartment="宽",
            ),
            part(
                "P202",
                "短挂衣杆 · 45 cm",
                ["挂衣杆", "衣通", "挂衣服的铁棍", "短杆", "横杆"],
                "第 6 页 B2，位于右侧窄柜上方，用于悬挂短衣。",
                1,
                "B",
                1700,
                length_mm=450,
                side="右",
                compartment="窄",
            ),
            part(
                "P203", "柜门铰链", ["合页", "铰链", "门轴"], "第 8 页 C，安装在左右门板内侧。", 4, "A", 500
            ),
            part(
                "P204",
                "固定螺丝",
                ["螺丝", "螺钉"],
                "第 2 页 D，五金袋内 M6 螺丝。",
                16,
                "A",
                20,
                thread="M6",
            ),
        ],
    }
    b = {
        "model": "WD-01",
        "edition": "V1",
        "name": "白橡木双门衣柜",
        "category": "衣柜",
        "parts": [
            part(
                "P101",
                "挂衣杆 · 120 cm",
                ["挂衣杆", "铁棍", "横杆"],
                "旧版第 4 页 B，整柜顶部安装。",
                1,
                "A",
                3300,
                length_mm=1200,
            )
        ],
    }
    d = {
        "model": "DK-02",
        "edition": "V1",
        "name": "榉木书桌",
        "category": "书桌",
        "parts": [
            part("D101", "桌腿", ["桌脚", "桌腿"], "第 3 页，桌面四角各一根。", 4, "A", 4900),
            part("D102", "连接件", ["角码", "连接件"], "第 5 页，连接桌面和桌腿。", 8, "A", 300),
        ],
    }

    return a, b, d


def seed(c):
    today = day()
    a, b, d = example_products()

    def line(n, p, age, wh="杭州仓", split=False):
        return {
            "ref": f"SO-{n}-1",
            "order_no": f"SO-{n}",
            "model": p["model"],
            "edition": p["edition"],
            "warehouse": wh,
            "units": 1,
            "parcels": [
                {
                    "box": k,
                    "tracking": f"YT{n}{k}",
                    "delivered": None if split and k == "B" else today - timedelta(days=age),
                }
                for k in sorted({x["box"] for x in p["parts"]})
            ],
        }

    lines = [
        line(1001, a, 2),
        line(1002, a, 1, split=True),
        line(1003, b, 4),
        line(1004, d, 3, "广州仓"),
        line(1005, a, 42),
    ]
    for i in range(60):
        lines.append(line(2000 + i, a if i % 3 else d, i + 1, "杭州仓" if i % 2 else "广州仓"))
    ingest(
        c,
        Intake(
            products=[a, b, d],
            lines=lines,
            policies=[{"version": "DEMO-1", "starts": "2000-01-01", "days": 30}],
        ),
    )
    for i in [1, 3, 5, 7, 8, 12, 21, 36, 44]:
        ref = f"SO-{2000 + i}-1"
        code, problem = ("D101", "桌脚只收到三根") if not i % 3 else ("P201", "左侧少了长挂衣杆")
        issue = "wrong" if i in (12, 44) else "missing"
        if issue == "wrong":
            problem = "收到的配件尺寸不对"
        key = f"EX-{i:03}"
        when = today - timedelta(days=i)
        wh = "杭州仓" if i % 2 else "广州仓"
        c.execute(
            """INSERT INTO care.cases(id,ref,issue,problem,owner_name,code,claimed,status,
            reason,suggestion,opened,updated) VALUES (%s,%s,%s,%s,'演示客服',%s,1,'received',
            '历史补发已签收','{}',%s,%s)""",
            (key, ref, issue, problem, code, when, when),
        )
        c.execute(
            """INSERT INTO care.replacements
              SELECT %s,warehouse,code,1,unit_fen+freight_fen,'演示审核',%s,%s,%s FROM care.stock
              WHERE code=%s AND warehouse=%s""",
            (key, when, "HX" + str(i), when, code, wh),
        )
        c.execute(
            """INSERT INTO care.actions(ticket,revision,actor,status,reason,at)
                     VALUES(%s,1,'演示审核','received','历史补发已签收',%s)""",
            (key, when),
        )

    from .cases import audit, change
    from .retrieval import match, parts

    for i, ref, issue, text, code in [
        (4, "SO-1005-1", "wrong", "收到的柜门铰链型号不匹配", "P203"),
        (3, "SO-1002-1", "missing", "只收到一箱，没有短杆", "P202"),
        (2, "SO-2006-1", "missing", "书桌的五金袋少了一个角码", "D102"),
        (1, "SO-2004-1", "missing", "衣柜里少了一根挂衣杆", None),
    ]:
        ticket = f"CS-10{i}"
        line = c.execute("SELECT * FROM care.lines WHERE ref=%s", (ref,)).fetchone()
        candidate = match(text, parts(c, line), issue=issue)
        c.execute(
            """INSERT INTO care.cases(id,ref,issue,problem,owner_name,status,reason,suggestion,opened)
               VALUES(%s,%s,%s,%s,'本机客服','clarify','请核实配件和数量。',%s,%s)""",
            (ticket, ref, issue, text, Jsonb(candidate), today),
        )
        audit(c, ticket, "本机客服")
        if code:
            change(c, ticket, 1, "本机客服", "confirm", code=code, claimed=1)
