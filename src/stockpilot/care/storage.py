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


def checkpoints():
    if _pool is None:
        raise RuntimeError("售后连接池未启动")
    return PostgresSaver(_pool)
