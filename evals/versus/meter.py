"""Stands in front of a model server and writes down what every answer took. Both sides of the comparison go through it,
so that neither counts its own work.

    python meter.py MODEL_SERVER PORT FILE

Each line of FILE is one request: when it came and ended, its pictures, the tokens that were read, reused and written,
and how long the model server worked on it by its own clock (llama.cpp says that; others leave it out). Also what was
written, so that work that nobody saw can be explained. llama.cpp is asked to say how far it is with every token, so
that an answer that was broken off counts too. Such a one counts for as long as it ran.

POST /meter/away with {"seconds": 5} makes the model server unreachable for that long, which also breaks off what it is
answering, as when it crashes and is started again.
"""

import asyncio
import json
import sys
import time

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

HOP = {"host", "content-length", "connection", "transfer-encoding", "accept-encoding"}


class Gone(Exception):
    """The model server "crashed" while it answered."""


class Meter:
    def __init__(self, target: str, file: str):
        self.http = httpx.AsyncClient(base_url=target, timeout=None, trust_env=False)
        self.out = open(file, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        self.away = 0.0
        self.crash = asyncio.Event()

    async def set_away(self, request: Request):
        self.away = time.time() + (await request.json())["seconds"]
        self.crash.set()
        self.crash = asyncio.Event()
        return JSONResponse({"until": self.away})

    async def forward(self, request: Request):
        body, came, crash = await request.body(), time.time(), self.crash
        if came < self.away:
            self.note(request, body, came, b"", 503)
            return JSONResponse({"error": {"message": "down"}}, 503)
        passed = body
        if request.method == "POST" and "completion" in request.url.path:
            try:
                passed = json.dumps(json.loads(body) | {"timings_per_token": True}).encode()
            except ValueError:
                pass
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
        there = self.http.build_request(
            request.method, request.url.path, params=request.query_params, headers=headers, content=passed
        )
        answer = await self.http.send(there, stream=True)
        got, first = bytearray(), []

        async def pieces():
            nonlocal first
            chunks = answer.aiter_raw().__aiter__()
            crashed = asyncio.create_task(crash.wait())
            try:
                while True:
                    piece = asyncio.ensure_future(anext(chunks, None))
                    await asyncio.wait({piece, crashed}, return_when=asyncio.FIRST_COMPLETED)
                    if not piece.done():
                        piece.cancel()
                        raise Gone
                    if piece.result() is None:
                        return
                    first = first or [time.time()]
                    got.extend(piece.result())
                    yield piece.result()
            finally:
                crashed.cancel()
                await answer.aclose()
                self.note(request, body, came, bytes(got), answer.status_code, *first)

        kept = {k: v for k, v in answer.headers.items() if k.lower() not in HOP}
        return StreamingResponse(pieces(), answer.status_code, kept)

    def note(self, request, body, came, got, status, first=None):
        if (
            request.method != "POST"
            or not request.url.path.endswith("completions")
            and "completion" not in request.url.path
        ):
            return
        try:
            asked = json.loads(body)
        except ValueError:
            return
        usage, timings, wrote, whole = {}, {}, "", b"[DONE]" in got or not asked.get("stream")
        for line in got.decode("utf-8", "replace").splitlines():
            line = line.removeprefix("data:").strip()
            if line.startswith("{"):
                try:
                    part = json.loads(line)
                except ValueError:
                    continue
                usage, timings = part.get("usage") or usage, part.get("timings") or timings
                wrote += part.get("content") if isinstance(part.get("content"), str) else ""
                for choice in part.get("choices") or ():
                    said = choice.get("delta") or choice.get("message") or {}
                    wrote += (said.get("reasoning_content") or "") + (said.get("content") or "")
                    for call in said.get("tool_calls") or ():
                        named = call.get("function") or {}
                        wrote += f"\n{named['name']} " if named.get("name") else ""
                        wrote += named.get("arguments") or ""
        worked = (timings["prompt_ms"] + timings["predicted_ms"]) / 1000 if timings else None
        if status == 200 and not whole:  # llama.cpp says nothing of what it wrote but held back
            worked = time.time() - came
        text = body.decode("utf-8", "replace")
        self.out.write(
            json.dumps(
                {
                    "came": came,
                    "first": first,
                    "ended": time.time(),
                    "whole": whole,
                    "status": status,
                    "path": request.url.path,
                    "pictures": text.count('"image_url":{')
                    + text.count('"image_url": {')
                    + len(
                        (asked.get("prompt") or {}).get("multimodal_data", [])
                        if isinstance(asked.get("prompt"), dict)
                        else []
                    ),
                    "sent": len(body),
                    "read": timings.get("prompt_n", usage.get("prompt_tokens")),
                    "reused": timings.get("cache_n"),
                    "written": timings.get("predicted_n", usage.get("completion_tokens")),
                    "worked": worked,
                    "wrote": wrote[:4000],
                }
            )
            + "\n"
        )


def app(target: str, file: str) -> Starlette:
    meter = Meter(target, file)
    methods = ["GET", "POST"]
    return Starlette(
        routes=[
            Route("/meter/away", meter.set_away, methods=["POST"]),
            Route("/{path:path}", meter.forward, methods=methods),
        ]
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app(sys.argv[1], sys.argv[3]), host="127.0.0.1", port=int(sys.argv[2]), log_level="warning")
