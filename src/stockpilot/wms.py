"""Tenant-specific WMS HTTP adapter. Explicit pull, ordered outbox, idempotent event keys."""

import os

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .db import connect
from .identity import tenant
from .observability import event


class Balance(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    wh: str
    sku: str
    on_hand: int = Field(ge=0)
    reserved: int = Field(ge=0)
    incoming: int = Field(ge=0)
    safety: int = Field(ge=0)

    @model_validator(mode="after")
    def check(self):
        if self.reserved > self.on_hand:
            raise ValueError("预留库存超过在库")
        return self


class Movement(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    order: str
    source: str
    target: str
    sku: str
    qty: int = Field(gt=0)
    phase: str = Field(pattern="^(ship|receive)$")


def enabled():
    return bool(os.getenv("WMS_URL"))


def client():
    if not enabled() or not os.getenv("WMS_TOKEN"):
        raise ValueError("未配置 WMS 连接")
    url = httpx.URL(os.environ["WMS_URL"])
    if url.scheme != "https" and url.host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("远程库存接口须使用 HTTPS")
    return httpx.Client(
        base_url=url,
        headers={"Authorization": "Bearer " + os.environ["WMS_TOKEN"], "X-Organization": tenant()},
        trust_env=False,
        timeout=4,
    )


def enqueue(c, event_id):
    if enabled():
        c.execute("INSERT INTO sp.wms_sync(event_id) VALUES(%s)", (event_id,))


def push():
    if not enabled():
        return
    with connect() as c:
        if not c.execute("SELECT pg_try_advisory_xact_lock(7624982) AS ok").fetchone()["ok"]:
            return
        pending = c.execute("""SELECT ws.event_id,t.id AS "order",t.source,t.target,t.sku,t.qty,
            CASE WHEN e.action='已发货' THEN 'ship' ELSE 'receive' END AS phase
            FROM sp.wms_sync ws JOIN sp.events e ON e.id=ws.event_id JOIN sp.transfers t ON t.id=e.transfer
            WHERE ws.sent IS NULL ORDER BY ws.event_id LIMIT 25""").fetchall()
        if not pending:
            return
        with client() as h:
            for row in pending:
                idx = row.pop("event_id")
                key = tenant() + ":" + row["order"] + ":" + row["phase"]
                try:
                    response = h.post("movements", json=row, headers={"Idempotency-Key": key})
                    response.raise_for_status()
                    if response.json().get("key") != key:
                        raise ValueError("WMS 回执不符")
                except (httpx.HTTPError, ValueError, AttributeError) as exc:
                    c.execute(
                        "UPDATE sp.wms_sync SET attempts=attempts+1,reason=%s WHERE event_id=%s",
                        (type(exc).__name__, idx),
                    )
                    event("wms", operation="retry", phase=row["phase"], error=type(exc).__name__)
                    break
                c.execute(
                    "UPDATE sp.wms_sync SET attempts=attempts+1,reason=NULL,sent=now() WHERE event_id=%s",
                    (idx,),
                )
                event("wms", operation="acknowledged", phase=row["phase"])


def reconcile(apply=False):
    with connect() as c, client() as h:
        c.execute("SELECT pg_advisory_xact_lock(7624982)")
        c.execute("LOCK TABLE sp.inventory IN SHARE ROW EXCLUSIVE MODE")
        if c.execute("SELECT 1 FROM sp.wms_sync WHERE sent IS NULL").fetchone():
            raise ValueError("尚有待确认的仓储变更，禁止覆盖")
        response = h.get("inventory")
        response.raise_for_status()
        payload = response.json()
        if payload["tenant"] != tenant():
            raise ValueError("组织不匹配")
        items = [Balance.model_validate(item) for item in payload["items"]]
        remote = {(b.wh, b.sku): b for b in items}
        local = {
            (r["wh"], r["sku"]): Balance(**r)
            for r in c.execute("SELECT wh,sku,on_hand,reserved,incoming,safety FROM sp.inventory")
        }
        if len(remote) != len(items) or remote.keys() != local.keys():
            raise ValueError("库存快照缺失、重复或出现未知仓库商品")
        diff = [v for k, v in remote.items() if local[k] != v]
        if apply and diff:
            if c.execute("SELECT 1 FROM sp.transfers WHERE status='in_transit'").fetchone():
                raise ValueError("存在在途调拨，请先核实收货")
            for row in diff:
                c.execute(
                    """UPDATE sp.inventory SET on_hand=%(on_hand)s,reserved=%(reserved)s,
                    incoming=%(incoming)s,safety=%(safety)s,version=version+1 WHERE wh=%(wh)s AND sku=%(sku)s""",
                    row.model_dump(),
                )
        return {
            "rows": len(local),
            "mismatches": len(diff),
            "applied": len(diff) if apply else 0,
            "keys": [[b.wh, b.sku] for b in diff],
        }
