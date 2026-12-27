import os
from tempfile import TemporaryDirectory

import pytest
from fastapi.testclient import TestClient

storage = TemporaryDirectory(prefix="sp-test-")
for k in (
    "API_KEY",
    "CARE_DEMO",
    "CARE_MODEL",
    "CARE_RETRIEVAL",
    "CARE_VISION_MODEL",
    "CARE_RL_CACHE",
    "CARE_OLIST_DIR",
    "OIDC_PUBLIC_KEY_FILE",
    "TENANT_ID",
    "WMS_URL",
    "WMS_TOKEN",
    "STOCKPILOT_LOG",
    "REVIEW_KEY",
    "LLM_URL",
    "MILVUS_URI",
    "REDIS_URL",
    "DATABASE_URL",
    "LANGFUSE_PUBLIC_KEY",
    "MCP_URL",
    "MCP_SIDECAR",
    "MCP_TOKEN",
    "MILVUS_TOKEN",
    "LANGFUSE_BASE_URL",
    "DUAL_APPROVAL_QTY",
    "ES_URL",
    "KIBANA_URL",
    "LOGSTASH_URL",
):
    os.environ.pop(k, None)
os.environ.update(STOCKPILOT_HOME=storage.name, RETRIEVAL="bm25", BUSINESS_DATE="2026-06-01")


@pytest.fixture
def client():
    from stockpilot import db
    from stockpilot.api import app

    db.init()
    with db.connect() as c:
        c.execute(
            "TRUNCATE sp.tasks,sp.approvals,sp.wms_sync,sp.events,sp.transfers,sp.notifications,sp.inventory,sp.warehouse,sp.product RESTART IDENTITY"
        )
    db.cache().flushdb()
    with TestClient(app) as api:
        yield api


@pytest.fixture
def warehouse_service(tmp_path, monkeypatch):
    import socket
    import subprocess
    import sys
    import time
    from uuid import uuid4

    import httpx

    from stockpilot import db, wms

    db.init()
    from integration.wms_service import initialize

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    path = tmp_path / "physical.db"
    url = f"http://127.0.0.1:{port}"
    monkeypatch.setenv("WMS_TOKEN", uuid4().hex)
    monkeypatch.setenv("WAREHOUSE_LEDGER", str(path))
    monkeypatch.setenv("WMS_URL", url)
    initialize([{k: r[k] for k in wms.Balance.model_fields} for r in db.inventory()])
    service = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "integration.wms_service:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ]
    )
    try:
        for _ in range(100):
            try:
                if wms.reconcile()["rows"] == 80:
                    break
            except httpx.ConnectError:
                time.sleep(0.08)
        else:
            pytest.fail("仓储服务未就绪")
        yield path
    finally:
        service.terminate()
        service.wait(timeout=10)
