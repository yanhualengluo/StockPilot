import logging
import os
import threading
from functools import lru_cache
from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from redis import Redis

HERE = Path(__file__).parent
HOME = Path(os.getenv("STOCKPILOT_HOME", ".runtime")).resolve()
HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
WH = {"HZ": "杭州仓", "SH": "上海仓", "GZ": "广州仓", "BJ": "北京仓", "CD": "成都仓"}
PRODUCTS = {
    f"SKU-{1001 + i}": (name, group)
    for i, (name, group) in enumerate(
        [
            ("无线蓝牙耳机", "影音数码"),
            ("便携充电宝", "数码配件"),
            ("机械键盘", "办公外设"),
            ("降噪耳机", "影音数码"),
            ("无线鼠标", "办公外设"),
            ("多口充电器", "数码配件"),
            ("蓝牙音箱", "影音数码"),
            ("桌面支架", "办公外设"),
            ("智能手环", "智能穿戴"),
            ("运动手表", "智能穿戴"),
            ("双口数据线", "数码配件"),
            ("扩展坞", "办公外设"),
            ("领夹麦克风", "影音数码"),
            ("磁吸电源", "数码配件"),
            ("无线触控板", "办公外设"),
            ("智能眼镜", "智能穿戴"),
        ]
    )
}
_lock = threading.Lock()


@lru_cache
def dsn():
    if url := os.getenv("DATABASE_URL"):
        return url
    import pgserver

    logging.getLogger("pgserver").setLevel(logging.WARNING)
    path = HOME / "pg"
    path.mkdir(exist_ok=True)
    with _lock:
        return pgserver.get_server(path).get_uri()


def connect():
    return psycopg.connect(dsn(), row_factory=dict_row, connect_timeout=6)


@lru_cache
def cache():
    if url := os.getenv("REDIS_URL"):
        return Redis.from_url(url, socket_timeout=3, socket_connect_timeout=2)
    import redislite

    return redislite.Redis(str(HOME / "cache.rdb"), serverconfig={"bind": "127.0.0.1"})


def init():
    from langgraph.checkpoint.postgres import PostgresSaver

    with connect() as c:
        c.execute("SELECT pg_advisory_xact_lock(7624901)")
        c.execute((HERE / "schema.sql").read_text())
        from .identity import bind

        bind(c, cache())
        if not c.execute("SELECT 1 FROM sp.inventory LIMIT 1").fetchone():
            with c.cursor() as cur:
                cur.executemany(
                    "INSERT INTO sp.warehouse VALUES (%s,%s,%s)",
                    [
                        (k, v, region)
                        for (k, v), region in zip(WH.items(), ["华东", "华东", "华南", "华北", "西南"])
                    ],
                )
                cur.executemany(
                    "INSERT INTO sp.product VALUES (%s,%s,%s)", [(k, *v) for k, v in PRODUCTS.items()]
                )
                rows = []
                for i, wh in enumerate(WH):
                    for j, sku in enumerate(PRODUCTS):
                        safety = 60 + (j * 13 + i * 11) % 74
                        reserved = 8 + (i * 5 + j * 9) % 37
                        free = 32 + ((i * 117 + j * 79 + i * j * 7) % 290)
                        if j == 0:
                            safety = 120
                            free = [18, 282, 180, 177, 92][i]
                        rows.append((wh, sku, free + reserved, reserved, safety))
                cur.executemany(
                    "INSERT INTO sp.inventory(wh,sku,on_hand,reserved,safety) VALUES (%s,%s,%s,%s,%s)", rows
                )
    with PostgresSaver.from_conn_string(dsn()) as saver:
        saver.setup()
    cache().ping()


def inventory(sku=None):
    with connect() as c:
        return c.execute(
            "SELECT * FROM sp.stock WHERE (%s::text IS NULL OR sku=%s) ORDER BY shortage DESC,sku,wh",
            (sku, sku),
        ).fetchall()


def transfers():
    with connect() as c:
        return c.execute("SELECT * FROM sp.transfers ORDER BY created DESC LIMIT 200").fetchall()
