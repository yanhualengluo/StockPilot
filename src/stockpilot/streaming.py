"""Task progress from real graph and tool events, followed by the committed response."""

import asyncio
import json
from uuid import uuid4

from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse

from . import graph
from .observability import progress

_running = set()


def frame(kind, payload):
    return "event: " + kind + "\ndata: " + json.dumps(jsonable_encoder(payload), ensure_ascii=False) + "\n\n"


def stream(question, session, requester, key=None):
    job = key or uuid4().hex
    queue = asyncio.Queue()

    async def process():
        token = progress.set(queue.put_nowait)
        try:
            result = await graph.run(job=job, question=question, session=session, requester=requester)
            queue.put_nowait(("result", result))
        except (graph.Conflict, ValueError) as exc:
            queue.put_nowait(("failure", {"message": str(exc)[:220]}))
        except Exception:  # noqa: BLE001 - never stream internal errors to the browser
            queue.put_nowait(("failure", {"message": "任务中断，可在任务记录中核对或重试。"}))
        finally:
            progress.reset(token)

    async def events():
        pending = asyncio.create_task(process())
        _running.add(pending)
        pending.add_done_callback(_running.discard)
        yield frame("accepted", {"id": job})
        while True:
            try:
                kind, payload = await asyncio.wait_for(queue.get(), timeout=12)
            except TimeoutError:
                yield ": keep-alive\n\n"
                continue
            yield frame(kind, payload)
            if kind != "progress":
                return

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
