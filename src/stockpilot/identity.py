"""Single organization per process, database and Redis logical database."""

import os
from pathlib import Path

import jwt
from fastapi import HTTPException


def enabled():
    return bool(os.getenv("OIDC_PUBLIC_KEY_FILE"))


def tenant():
    return os.getenv("TENANT_ID", "demo")


def principal(token):
    try:
        key = Path(os.environ["OIDC_PUBLIC_KEY_FILE"]).read_bytes()
        claims = jwt.decode(
            token,
            key,
            algorithms=["RS256"],
            issuer=os.environ["OIDC_ISSUER"],
            audience=os.getenv("OIDC_AUDIENCE", "stockpilot"),
            options={"require": ["sub", "exp", "iss", "aud", "tenant", "roles"]},
        )
    except (jwt.PyJWTError, ValueError) as exc:
        raise HTTPException(401, "登录凭证无效或已过期") from exc
    roles = claims["roles"]
    if (
        claims["tenant"] != tenant()
        or not isinstance(roles, list)
        or not all(isinstance(r, str) for r in roles)
    ):
        raise HTTPException(403, "组织或岗位权限不匹配")
    return claims["sub"], set(roles)


def bind(c, redis):
    org = tenant()
    c.execute("INSERT INTO sp.instance(singleton,tenant) VALUES (true,%s) ON CONFLICT DO NOTHING", (org,))
    if c.execute("SELECT tenant FROM sp.instance").fetchone()["tenant"] != org:
        raise RuntimeError("该数据库已被其他组织使用")
    redis.set("sp:tenant", org, nx=True)
    if redis.get("sp:tenant").decode() != org:
        raise RuntimeError("请为每个组织配置独立的 Redis 逻辑库")


async def gate(conn, job, requester, action, result):
    """Called under the per-task session lock. Pin approvals to one immutable revision."""
    actor = action["actor"]
    if actor == requester:
        raise HTTPException(403, "申请人不能审批自己的调拨")
    revision = result["revision"]
    double = result["proposal"]["qty"] >= int(os.getenv("DUAL_APPROVAL_QTY", "50"))
    first = await (
        await conn.execute(
            "SELECT actor FROM sp.approvals WHERE task=%s AND revision=%s AND stage=1", (job, revision)
        )
    ).fetchone()
    if first and double and first[0] == actor:
        if action["approve"]:
            return False
        raise HTTPException(403, "复核人必须与初审人不同")
    stage = 2 if double and first else 1
    if ("supervisor" if stage == 2 else "reviewer") not in action["roles"]:
        raise HTTPException(403, "需主管复核" if stage == 2 else "需仓库审核员初审")
    async with conn.transaction():
        cursor = await conn.execute(
            """INSERT INTO sp.approvals(task,revision,stage,actor,approved)
                VALUES(%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING actor""",
            (job, revision, stage, actor, action["approve"]),
        )
        if not await cursor.fetchone():
            saved = await (
                await conn.execute(
                    "SELECT actor,approved FROM sp.approvals WHERE task=%s AND revision=%s AND stage=%s",
                    (job, revision, stage),
                )
            ).fetchone()
            if saved != (actor, action["approve"]):
                raise HTTPException(409, "已记录其他审批决定")
        if double and stage == 1 and action["approve"]:
            await conn.execute(
                """UPDATE sp.tasks SET updated=now(),result=result||jsonb_build_object(
                    'stage',2,'answer',%s::text) WHERE id=%s""",
                ("初审已通过，请由另一位主管复核。" + result["answer"], job),
            )
            return False
    return True
