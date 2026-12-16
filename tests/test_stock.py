import os
from tempfile import TemporaryDirectory

import pytest
from fastapi.testclient import TestClient

sandbox = TemporaryDirectory()
for key in ("DATABASE_URL", "REDIS_URL", "LLM_URL", "RETRIEVAL", "MILVUS_URI"):
    os.environ.pop(key, None)
os.environ["STOCKPILOT_HOME"] = sandbox.name
os.environ["BUSINESS_DATE"] = "2026-06-01"


@pytest.fixture
def client():
    from stockpilot.api import app

    with TestClient(app) as api:
        yield api


def test_workspace(client):
    data = client.get("/api/workspace").raise_for_status().json()
    assert len(data["stock"]) == len(data["warehouses"]) * 16 == 80
    assert data["rank"][0] == "HZ:SKU-1001"
    for row in data["stock"]:
        assert row["available"] == row["on_hand"] - row["reserved"]
        assert row["shortage"] == max(0, row["safety"] - row["available"] - row["incoming"])
