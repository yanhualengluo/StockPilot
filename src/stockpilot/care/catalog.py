"""Versioned product records and parcel manifests. All imports are atomic."""

import os
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field

from .. import db, identity, policy

Key = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,48}$")]
Name = Annotated[str, Field(min_length=1, max_length=60)]
Qty = Annotated[int, Field(ge=1, le=10000, strict=True)]
Money = Annotated[int, Field(ge=0, le=10000000, strict=True)]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Supply(Body):
    warehouse: Name
    available: int = Field(ge=0, le=10000000, strict=True)
    unit_fen: Money
    freight_fen: Money


class Specification(Body):
    length_mm: int | None = Field(default=None, ge=1, le=100000, strict=True)
    side: Literal["左", "右"] | None = None
    compartment: Literal["宽", "窄"] | None = None
    thread: str | None = Field(default=None, pattern=r"^M[0-9]{1,3}(?:[.][0-9]+)?$")


class Part(Body):
    spec: Specification = Field(default_factory=Specification)
    code: Key
    name: Name
    aliases: list[Name] = Field(default_factory=list, max_length=20)
    instruction: str = Field(min_length=1, max_length=500)
    pieces: Qty
    box: Key
    initial_stock: list[Supply] = Field(default_factory=list, max_length=50)


class Parcel(Body):
    box: Key
    tracking: Key
    delivered: date | None = None


class Product(Body):
    model: Key
    edition: Key
    name: Name
    category: Name
    parts: list[Part] = Field(min_length=1, max_length=300)


class Line(Body):
    ref: Key
    order_no: Key
    model: Key
    edition: Key
    warehouse: Name
    units: Qty
    parcels: list[Parcel] = Field(min_length=1, max_length=100)


class Rule(Body):
    version: Key
    starts: date
    ends: date | None = None
    days: int = Field(ge=0, le=3650, strict=True)


class Guide(Body):
    model: Key
    edition: Key
    source: Name
    page: int = Field(ge=1, le=10000, strict=True)
    section: Name
    title: str = Field(min_length=1, max_length=100)
    body: str = Field(min_length=1, max_length=500)


class Intake(Body):
    guides: list[Guide] = Field(default_factory=list, max_length=500)
    products: list[Product] = Field(default_factory=list, max_length=100)
    lines: list[Line] = Field(default_factory=list, max_length=500)
    policies: list[Rule] = Field(default_factory=list, max_length=50)


def day():
    return date.fromisoformat(policy.today())


def unique(values):
    if len(values) != len(set(values)):
        raise ValueError("同一清单内不能重复编号")


def ingest(c, data: Intake):
    c.execute("SELECT pg_advisory_xact_lock(7630111)")
    for rule in data.policies:
        if rule.ends and rule.ends <= rule.starts:
            raise ValueError("政策失效日必须晚于生效日")
        if c.execute(
            """SELECT 1 FROM care.policy WHERE
                        daterange(starts,ends) && daterange(%s,%s)""",
            (rule.starts, rule.ends),
        ).fetchone():
            raise ValueError("补发政策的生效日期重叠")
        c.execute(
            "INSERT INTO care.policy VALUES (%s,%s,%s,%s)", (rule.version, rule.starts, rule.ends, rule.days)
        )
    for item in data.products:
        unique([p.code for p in item.parts])
        c.execute(
            "INSERT INTO care.products VALUES (%s,%s,%s,%s)",
            (item.model, item.edition, item.name, item.category),
        )
        for p in item.parts:
            part = (p.code, p.name, p.aliases, p.instruction)
            c.execute("INSERT INTO care.parts VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING", part)
            if c.execute(
                "SELECT 1 FROM care.parts WHERE code=%s AND (name,aliases,instruction) "
                "IS DISTINCT FROM (%s,%s::text[],%s)",
                part,
            ).fetchone():
                raise ValueError(f"配件 {p.code} 的信息和已有资料冲突")
            c.execute(
                "INSERT INTO care.bom(model,edition,code,box,pieces,spec) VALUES (%s,%s,%s,%s,%s,%s)",
                (
                    item.model,
                    item.edition,
                    p.code,
                    p.box,
                    p.pieces,
                    Jsonb(p.spec.model_dump(exclude_none=True)),
                ),
            )
            for stock in p.initial_stock:
                c.execute(
                    "INSERT INTO care.stock(warehouse,code,available,unit_fen,freight_fen) "
                    "VALUES (%s,%s,%s,%s,%s)",
                    (stock.warehouse, p.code, stock.available, stock.unit_fen, stock.freight_fen),
                )
    for guide in data.guides:
        if not c.execute(
            "SELECT 1 FROM care.products WHERE model=%s AND edition=%s", (guide.model, guide.edition)
        ).fetchone():
            raise ValueError("资料须绑定已有的型号和版本")
        c.execute(
            """INSERT INTO care.guides(model,edition,source,page,section,title,body)
                     VALUES (%(model)s,%(edition)s,%(source)s,%(page)s,%(section)s,%(title)s,%(body)s)""",
            guide.model_dump(),
        )
    for line in data.lines:
        boxes = [p.box for p in line.parcels]
        unique(boxes)
        refs = c.execute(
            "SELECT DISTINCT box FROM care.bom WHERE model=%s AND edition=%s", (line.model, line.edition)
        ).fetchall()
        if {row["box"] for row in refs} != set(boxes):
            raise ValueError("包裹清单必须覆盖该型号和版本的全部箱号")
        c.execute(
            "INSERT INTO care.lines VALUES (%s,%s,%s,%s,%s,%s)",
            (line.ref, line.order_no, line.model, line.edition, line.units, line.warehouse),
        )
        for p in line.parcels:
            if p.delivered and p.delivered > day():
                raise ValueError("签收日期不能在未来")
            c.execute(
                "INSERT INTO care.parcels VALUES (%s,%s,%s,%s)", (line.ref, p.box, p.tracking, p.delivered)
            )
    return {
        **({"guides": len(data.guides)} if data.guides else {}),
        "products": len(data.products),
        "lines": len(data.lines),
        "policies": len(data.policies),
    }


def demo():
    return (
        not identity.enabled()
        and identity.tenant() == "demo"
        and os.getenv("CARE_DEMO", "0" if os.getenv("DATABASE_URL") else "1") == "1"
    )


def init():
    with db.connect() as c:
        c.execute("SELECT pg_advisory_xact_lock(7630111)")
        c.execute(Path(__file__).with_name("schema.sql").read_text())
        if demo() and not c.execute("SELECT 1 FROM care.products LIMIT 1").fetchone():
            from .fixtures import seed

            seed(c)
        elif demo() and c.execute("SELECT 1 FROM care.policy WHERE version='DEMO-1'").fetchone():
            from .fixtures import sample_guides

            sample_guides(c)

        if (source := os.getenv("CARE_OLIST_DIR")) and not c.execute(
            "SELECT 1 FROM care.olist LIMIT 1"
        ).fetchone():
            from .history import load

            load(c, source)
