from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import db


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
