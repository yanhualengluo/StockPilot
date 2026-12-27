from itertools import product

import pytest

from stockpilot import db
from stockpilot.care import history
from stockpilot.care.simulation import LIMIT, Episode, Task, expert


def test_historical_import_is_read_only_and_deduplicated(client, tmp_path):
    files = {
        "product_category_name_translation": "product_category_name,product_category_name_english\nmesa,office_furniture\n",
        "olist_products_dataset": "product_id,product_category_name\np1,mesa\n",
        "olist_orders_dataset": (
            "order_id,order_status,order_purchase_timestamp,order_delivered_carrier_date,"
            "order_delivered_customer_date,order_estimated_delivery_date\n"
            "abc123456789,delivered,2018-08-21,2018-08-22,2018-08-31,2018-08-24\n"
            "canceled,canceled,2018-08-20,,,2018-08-24\n"
        ),
        "olist_order_items_dataset": "order_id,order_item_id,product_id\nabc123456789,1,p1\nabc123456789,2,p1\ncanceled,1,p1\n",
    }
    for name, rows in files.items():
        (tmp_path / (name + ".csv")).write_text(rows)
    assert len(list(history.timelines(tmp_path))) == 2
    with db.connect() as c:
        before = c.execute("SELECT count(*) FROM care.quality").fetchone()
        history.load(c, tmp_path)
    info = client.get("/api/care/history").json()
    assert (info["orders"], info["items"], info["delivered"], info["furniture"]) == (2, 3, 1, 2)
    assert info["categories"] == [{"category": "office_furniture", "orders": 1, "dated": 1, "late": 1}]
    sample = client.get("/api/care/history/office_furniture").json()
    assert len(sample) == 1 and sample[0]["delay"] == 7 and sample[0]["ref"] == "abc1234567"
    assert client.get("/api/care/lines/abc123456789").status_code == 404
    (tmp_path / "olist_order_items_dataset.csv").write_text("order_id,order_item_id,product_id\n")
    with pytest.raises(ValueError, match="空订单"), db.connect() as c:
        history.load(c, tmp_path)
    assert client.get("/api/care/history").json() == info
    with db.connect() as c:
        assert before == c.execute("SELECT count(*) FROM care.quality").fetchone()
        c.execute("TRUNCATE care.olist_items,care.olist")


def test_observations_hide_unchecked_facts_and_require_evidence():
    a = Episode(Task(True, True, 2, 4, 1, True, 1, "柜体"))
    b = Episode(Task(True, False, 2, 1, 0, False, 0, "柜体"))
    assert a.observe() == b.observe() and a.legal() == b.legal()
    with pytest.raises(ValueError):
        a.step(2)
    a.step(a.task.outcome())
    assert a.done and not a.success
    b.step(0)
    with pytest.raises(ValueError):
        b.step(0)
    b.step(5)
    assert b.done and b.success


def test_simulation_all_combinations_fit_tool_budget():
    flags = (False, True)
    for fields in product(flags, flags, (1, 2), (1, 2, 4), (0, 1, 2), flags, (0, 1, 2, 4)):
        task = Task(*fields, "柜体")
        episode = Episode(task)
        for action in expert(task):
            episode.step(action)
        assert episode.done and episode.success and len(episode.actions) <= LIMIT
