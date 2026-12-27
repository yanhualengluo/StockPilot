"""Read-only Olist order timelines. No names, addresses or free text are imported."""

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path

FURNITURE = {
    "furniture_decor",
    "office_furniture",
    "furniture_bedroom",
    "furniture_living_room",
    "furniture_mattress_and_upholstery",
    "kitchen_dining_laundry_garden_furniture",
}


def read(path, name):
    with (Path(path) / (name + ".csv")).open(encoding="utf-8-sig", newline="") as file:
        yield from csv.DictReader(file)


@dataclass(frozen=True)
class Shipment:
    order: str
    item: str
    product: str
    category: str
    purchased: date
    delivered: date
    expected: date


def catalog(path):
    translations = {
        r["product_category_name"]: r["product_category_name_english"]
        for r in read(path, "product_category_name_translation")
    }
    return {
        r["product_id"]: translations.get(r["product_category_name"], "other")
        for r in read(path, "olist_products_dataset")
    }


def timelines(path):
    products = catalog(path)
    orders = {}
    for r in read(path, "olist_orders_dataset"):
        if r["order_status"] != "delivered" or not r["order_delivered_customer_date"]:
            continue
        dates = tuple(
            date.fromisoformat(r[k][:10])
            for k in (
                "order_purchase_timestamp",
                "order_delivered_customer_date",
                "order_estimated_delivery_date",
            )
        )
        if dates[1] >= dates[0]:
            orders[r["order_id"]] = dates
    for r in read(path, "olist_order_items_dataset"):
        key = r["order_id"]
        cat = products[r["product_id"]]
        if key in orders and cat in FURNITURE:
            yield Shipment(key, r["order_item_id"], r["product_id"], cat, *orders[key])


def load(c, path):
    products = catalog(path)
    with c.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(7630112)")
        cur.execute("CREATE TEMP TABLE timeline (LIKE care.olist INCLUDING ALL) ON COMMIT DROP")
        cur.execute("CREATE TEMP TABLE items (LIKE care.olist_items INCLUDING ALL) ON COMMIT DROP")
        with cur.copy("COPY timeline FROM STDIN") as output:
            for row in read(path, "olist_orders_dataset"):
                output.write_row(
                    [
                        row[k] or None
                        for k in (
                            "order_id",
                            "order_status",
                            "order_purchase_timestamp",
                            "order_delivered_carrier_date",
                            "order_delivered_customer_date",
                            "order_estimated_delivery_date",
                        )
                    ]
                )
        with cur.copy("COPY items FROM STDIN") as output:
            for row in read(path, "olist_order_items_dataset"):
                output.write_row(
                    [row["order_id"], row["order_item_id"], row["product_id"], products[row["product_id"]]]
                )
        if not cur.execute("SELECT 1 FROM items LIMIT 1").fetchone():
            raise ValueError("拒绝导入空订单明细")
        cur.execute("DELETE FROM care.olist_items")
        cur.execute("DELETE FROM care.olist")
        cur.execute("INSERT INTO care.olist SELECT * FROM timeline")
        cur.execute("INSERT INTO care.olist_items SELECT * FROM items")
        return summary(c)


def summary(c):
    totals = c.execute("""SELECT count(*) AS orders, count(*) FILTER (WHERE status='delivered') AS delivered,
        min(purchased)::date AS start,max(purchased)::date AS finish FROM care.olist""").fetchone()
    if not totals["orders"]:
        return totals
    items = c.execute(
        """SELECT count(*) AS items,count(DISTINCT order_id) FILTER(WHERE category=ANY(%s)) AS furniture
                       FROM care.olist_items""",
        (sorted(FURNITURE),),
    ).fetchone()
    by_category = c.execute(
        """WITH lines AS (
        SELECT DISTINCT order_id,category FROM care.olist_items WHERE category=ANY(%s))
        SELECT category,count(*) AS orders,count(delivered) AS dated,
          count(*) FILTER(WHERE delivered::date>expected::date) AS late
        FROM lines JOIN care.olist USING(order_id) WHERE status='delivered'
        GROUP BY category ORDER BY orders DESC""",
        (sorted(FURNITURE),),
    ).fetchall()
    return {**totals, **items, "categories": by_category}


def examples(c, category):
    if category not in FURNITURE:
        raise ValueError("请选择家具品类")
    return c.execute(
        """SELECT ref,purchased,carrier,delivered,expected,delay FROM (
        SELECT left(o.order_id,10) AS ref, o.purchased, o.carrier, o.delivered, o.expected,
        row_number() OVER (PARTITION BY o.delivered::date>o.expected::date ORDER BY o.purchased DESC,o.order_id) AS pos,
        o.delivered::date-o.expected::date AS delay
        FROM care.olist o WHERE o.status='delivered' AND o.delivered IS NOT NULL AND EXISTS
        (SELECT 1 FROM care.olist_items i WHERE i.order_id=o.order_id AND i.category=%s)
        ) sample WHERE pos<=15 ORDER BY (delay>0) DESC,purchased DESC,ref""",
        (category,),
    ).fetchall()


if __name__ == "__main__":
    import argparse

    from .. import db
    from . import catalog as products_module

    parser = argparse.ArgumentParser(description="导入 Olist 订单与物流时间，不改变售后业务表")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    db.init()
    products_module.init()
    with db.connect() as conn:
        print(load(conn, args.path))
