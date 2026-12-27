"""Carrier events are receipts. They cannot initiate a replacement or approve a proposal."""

from datetime import date
from typing import Literal

from psycopg.types.json import Jsonb

from . import cases
from .catalog import Body, Key, day


class ParcelDelivered(Body):
    kind: Literal["parcel_delivered"]
    event: Key
    ref: Key
    box: Key
    tracking: Key
    occurred: date


class ReplacementUpdate(Body):
    kind: Literal["dispatched", "received"]
    event: Key
    ticket: Key
    tracking: Key
    occurred: date


def record(c, update, actor):
    if update.occurred > day():
        raise ValueError("物流事件日期不能在未来")
    payload = update.model_dump(mode="json")
    inserted = c.execute(
        """INSERT INTO care.carrier_events(id,payload,actor) VALUES (%s,%s,%s)
                          ON CONFLICT DO NOTHING RETURNING id""",
        (update.event, Jsonb(payload), actor),
    ).fetchone()
    if not inserted:
        stored = c.execute("SELECT payload FROM care.carrier_events WHERE id=%s", (update.event,)).fetchone()
        if stored["payload"] != payload:
            cases.conflict("该物流事件编号已用于其他内容")
        return {"event": update.event, "applied": False}
    if isinstance(update, ParcelDelivered):
        cases.one(c, "lines", "ref", update.ref, True)
        parcel = c.execute(
            "SELECT * FROM care.parcels WHERE ref=%s AND box=%s FOR UPDATE", (update.ref, update.box)
        ).fetchone()
        if not parcel or parcel["tracking"] != update.tracking:
            cases.conflict("原包裹和运单不匹配")
        if parcel["delivered"] and parcel["delivered"] != update.occurred:
            cases.conflict("原包裹已有不同的签收日期")
        applied = parcel["delivered"] is None
        if applied:
            c.execute(
                "UPDATE care.parcels SET delivered=%s WHERE ref=%s AND box=%s",
                (update.occurred, update.ref, update.box),
            )
    else:
        case = cases.one(c, "cases", "id", update.ticket, True)
        shipment = cases.one(c, "replacements", "ticket", update.ticket, True)
        if update.occurred < shipment["approved_on"]:
            cases.conflict("物流事件早于补发审批")
        if shipment["tracking"] and shipment["tracking"] != update.tracking:
            cases.conflict("补发运单不匹配")
        if update.kind == "received":
            if shipment["dispatched_on"] and update.occurred < shipment["dispatched_on"]:
                cases.conflict("签收日期早于发货日期")
            if shipment["received_on"] and shipment["received_on"] != update.occurred:
                cases.conflict("补发已有不同的签收日期")
            applied = case["status"] != "received"
            if applied:
                cases.change(c, update.ticket, case["revision"], actor, "receive", occurred=update.occurred)
        else:
            if shipment["dispatched_on"] and shipment["dispatched_on"] != update.occurred:
                cases.conflict("补发已有不同的发货日期")
            applied = case["status"] == "allocated"
            if applied:
                cases.change(
                    c,
                    update.ticket,
                    case["revision"],
                    actor,
                    "ship",
                    tracking=update.tracking,
                    occurred=update.occurred,
                )
    return {"event": update.event, "applied": applied}
