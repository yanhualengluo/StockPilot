import json
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from . import db
from .planning import understand
from .query import METRICS, query
from .search import retrieve


@asynccontextmanager
async def lifespan(app):
    db.init()
    yield


app = FastAPI(title="StockPilot · 库存工作台", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(db.HERE / "static/index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/workspace")
def workspace():
    stock = db.inventory()
    rank = [f"{row['wh']}:{row['sku']}" for row in stock if row["shortage"]]
    return {"stock": stock, "rank": rank[:10], "warehouses": db.WH}


app.mount("/assets", StaticFiles(directory=db.HERE / "static/assets", check_dir=False), name="assets")


class Ask(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=300)
    session: str | None = Field(None, pattern=r"^[a-f0-9]{32}$")


@app.post("/api/ask")
def ask(req: Ask):
    session = req.session or uuid4().hex
    key = "sp:session:" + session
    last = db.cache().get(key)
    try:
        plan, origin = understand(req.question, json.loads(last) if last else None)
        if plan.route == "query":
            data = query(req.question, plan)
            labels = [
                db.WH.get(x.get("bucket"), x.get("bucket", "合计")) + " " + str(x["value"] or 0) + " 件"
                for x in data["rows"]
            ]
            result = {
                "answer": METRICS[plan.metric][0] + " · " + ("，".join(labels) or "无匹配库存"),
                "data": data,
            }
            db.cache().setex(key, 1800, plan.model_dump_json())

        elif plan.route == "policy":
            rules = retrieve(req.question)
            hits = rules["hits"]
            answer = hits[0]["text"] if hits else "该日期没有可用的制度版本"
            result = {"answer": answer, "rules": rules}

        else:
            raise ValueError("仅支持查询，请使用库存工作台中的示例问题")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"session": session, "result": dict(result, plan=plan.model_dump(), origin=origin)}
