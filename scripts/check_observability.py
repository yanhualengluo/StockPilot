"""Read back a transfer by trace ID across Langfuse, Elasticsearch and Kibana."""

import json
import os
import sys
from pathlib import Path

import httpx


def check(trace_id=None):
    stages = {"route", "investigate", "decide"}
    with httpx.Client(
        base_url=os.environ["LANGFUSE_BASE_URL"] + "/api/public/",
        trust_env=False,
        timeout=20,
        auth=(os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"]),
    ) as lf:
        ids = (
            [trace_id]
            if trace_id
            else [x["id"] for x in lf.get("traces?limit=40").raise_for_status().json()["data"]]
        )
        for tid in ids:
            trace = lf.get("traces/" + tid).raise_for_status().json()
            obs = trace["observations"]
            if stages <= {o["name"] for o in obs} and any(o["type"] == "GENERATION" for o in obs):
                break
        else:
            raise ValueError("没有查到包含调拨与模型调用的追踪记录，请先通过模型服务生成一笔调拨建议")
    with httpx.Client(trust_env=False, timeout=20) as h:
        es = os.getenv("ES_URL", "http://127.0.0.1:19257")
        base = os.getenv("KIBANA_URL", "http://127.0.0.1:15657")
        url = base + "/api/data_views/data_view"
        view = {
            "id": "stockpilot-events",
            "name": "StockPilot 任务与工具",
            "title": "stockpilot-events-*",
            "timeFieldName": "@timestamp",
        }
        if h.get(url + "/" + view["id"]).status_code == 404:
            h.post(url, json={"data_view": view}, headers={"kbn-xsrf": "stockpilot"}).raise_for_status()
        loaded = h.get(url + "/" + view["id"]).raise_for_status().json()["data_view"]
        assert loaded["title"] == view["title"]
        hits = (
            h.post(
                es + "/" + view["title"] + "/_search",
                json={"size": 200, "query": {"term": {"trace_id.keyword": tid}}},
            )
            .raise_for_status()
            .json()["hits"]["hits"]
        )
        status = h.get(base + "/api/status").raise_for_status().json()
    gens = [o for o in obs if o["type"] == "GENERATION"]
    docs = sorted({d for o in obs for d in (o.get("output") or {}).get("documents", [])})
    assert docs and sum(o["usage"]["total"] for o in gens) > 0
    assert stages <= {r["_source"].get("operation") for r in hits}
    assert all(
        o["name"]
        in {r["_source"].get("operation") or "" for r in hits} | {r["_source"].get("tool") for r in hits}
        for o in obs
    )
    return {
        "trace_id": tid,
        "stages": sorted(stages),
        "agents": sorted({o["name"] for o in obs if o["name"].endswith("_agent")}),
        "documents": docs,
        "models": [o["model"] for o in gens],
        "tokens": sum(o["usage"]["total"] for o in gens),
        "langfuse_observations": len(obs),
        "elasticsearch_events": len(hits),
        "kibana": status["status"]["overall"]["level"],
        "view": loaded["title"],
        "version": status["version"]["number"],
    }


if __name__ == "__main__":
    evidence = json.dumps(check(sys.argv[1] if len(sys.argv) > 1 else None), ensure_ascii=False, indent=2)
    print(evidence)
    Path("results").mkdir(exist_ok=True)
    Path("results/observability.json").write_text(evidence + "\n")
