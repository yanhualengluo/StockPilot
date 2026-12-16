"""Standalone reference warehouse service. Its ledger is SQLite, separate from the Agent's database."""

import hmac
import json
import os
import sqlite3
from contextlib import contextmanager

from fastapi import Depends, FastAPI, Header, HTTPException

from stockpilot.identity import tenant
from stockpilot.wms import Balance, Movement


@contextmanager
def transaction():
    c = sqlite3.connect(os.environ["WAREHOUSE_LEDGER"], timeout=5)
    c.row_factory = sqlite3.Row
    try:
        with c:
            c.execute("BEGIN IMMEDIATE")
            yield c
    finally:
        c.close()


def initialize(items):
    with transaction() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS inventory(wh TEXT, sku TEXT,on_hand INTEGER CHECK (on_hand>=reserved),
            reserved INTEGER,incoming INTEGER CHECK(incoming>=0),safety INTEGER, PRIMARY KEY(wh,sku))""")
        c.execute("CREATE TABLE IF NOT EXISTS events(key TEXT PRIMARY KEY,body TEXT NOT NULL)")
        c.executemany(
            "INSERT INTO inventory VALUES(:wh,:sku,:on_hand,:reserved,:incoming,:safety)",
            [Balance(**item).model_dump() for item in items],
        )


def authenticate(authorization: str = Header(), x_organization: str = Header()):
    if x_organization != tenant() or not hmac.compare_digest(
        authorization, "Bearer " + os.environ["WMS_TOKEN"]
    ):
        raise HTTPException(403)


app = FastAPI(dependencies=[Depends(authenticate)])


@app.get("/inventory")
def inventory():
    with transaction() as c:
        return {
            "tenant": tenant(),
            "items": [dict(r) for r in c.execute("SELECT * FROM inventory ORDER BY sku,wh")],
        }


@app.post("/movements")
def move(m: Movement, idempotency_key: str = Header()):
    key = tenant() + ":" + m.order + ":" + m.phase
    if key != idempotency_key or m.source == m.target:
        raise HTTPException(409)
    with transaction() as c:
        existing = c.execute("SELECT body FROM events WHERE key=?", (key,)).fetchone()
        if existing:
            if json.loads(existing["body"]) != m.model_dump():
                raise HTTPException(409)
            return {"key": key, "replay": True}
        if m.phase == "ship":
            a = c.execute(
                "UPDATE inventory SET on_hand=on_hand-? WHERE wh=? AND sku=? AND on_hand-reserved>=?",
                (m.qty, m.source, m.sku, m.qty),
            )
            b = c.execute(
                "UPDATE inventory SET incoming=incoming+? WHERE wh=? AND sku=?", (m.qty, m.target, m.sku)
            )
            if a.rowcount != 1 or b.rowcount != 1:
                raise HTTPException(409)
        else:
            ship = c.execute(
                "SELECT body FROM events WHERE key=?", (tenant() + ":" + m.order + ":ship",)
            ).fetchone()
            if not ship or json.loads(ship["body"]) != dict(m.model_dump(), phase="ship"):
                raise HTTPException(409)
            if (
                c.execute(
                    "UPDATE inventory SET incoming=incoming-?,on_hand=on_hand+? WHERE wh=? AND sku=? AND incoming>=?",
                    (m.qty, m.qty, m.target, m.sku, m.qty),
                ).rowcount
                != 1
            ):
                raise HTTPException(409)
        c.execute("INSERT INTO events VALUES(?,?)", (key, m.model_dump_json()))
        return {"key": key, "replay": False}
