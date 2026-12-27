"""Bound concurrent care transactions; never retain a connection during model inference."""

from contextlib import contextmanager

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .. import db

_pool = None


@contextmanager
def managed_connections():
    global _pool
    with ConnectionPool(
        db.dsn(),
        min_size=1,
        max_size=12,
        timeout=10,
        kwargs={"row_factory": dict_row, "connect_timeout": 6},
        name="care",
        open=True,
    ) as pool:
        _pool = pool
        try:
            yield
        finally:
            _pool = None


def connect():
    return _pool.connection() if _pool is not None else db.connect()


class CareSaver(PostgresSaver):
    """Commit the completed turn and its follow-up together."""

    def __init__(self, pool, on_turn):
        super().__init__(pool)
        self.on_turn = on_turn

    def put(self, config, checkpoint, metadata, new_versions):
        values = checkpoint["channel_values"]
        if "history" not in new_versions or not values.get("history"):
            return super().put(config, checkpoint, metadata, new_versions)
        with self.lock, connect() as c, c.transaction():
            result = PostgresSaver(c).put(config, checkpoint, metadata, new_versions)
            self.on_turn(c, config["configurable"]["thread_id"], values)
            return result


def checkpoints(on_turn=None):
    if _pool is None:
        raise RuntimeError("售后连接池未启动")
    return CareSaver(_pool, on_turn) if on_turn else PostgresSaver(_pool)
