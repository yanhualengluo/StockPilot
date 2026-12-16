"""Start a separate warehouse ledger. Seed from local PostgreSQL once; never reset on restart."""

import os
import secrets
from pathlib import Path

import uvicorn

from integration.wms_service import app, initialize, transaction
from stockpilot import db

if __name__ == "__main__":
    if os.environ.get("DATABASE_URL") or os.environ.get("REDIS_URL") or os.environ.get("STOCKPILOT_HOME"):
        raise SystemExit("本脚本只读取本地演示数据库")
    os.umask(0o077)
    env = Path(".runtime/wms-client.env")
    if not env.exists():
        with env.open("x") as f:
            f.write("WMS_URL=http://127.0.0.1:18121\nWMS_TOKEN=" + secrets.token_hex(24) + "\n")
    settings = dict(x.split("=", 1) for x in env.read_text().splitlines())
    os.environ.update(
        WMS_TOKEN=settings["WMS_TOKEN"], WAREHOUSE_LEDGER=".runtime/demo-ledger.db", TENANT_ID="demo"
    )
    with transaction() as ledger:
        exists = ledger.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='inventory'"
        ).fetchone()
    if not exists:
        db.init()
        with db.connect() as c:
            initialize(
                c.execute("SELECT wh,sku,on_hand,reserved,incoming,safety FROM sp.inventory").fetchall()
            )
    uvicorn.run(app, host="127.0.0.1", port=18121)
