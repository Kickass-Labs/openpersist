"""How soon can an app carry out each call of an answer that has several?

    python evals/several.py http://127.0.0.1:8106            # llama.cpp
    python evals/several.py http://127.0.0.1:8106 --takes 1  # functions that take longer

Asks the model for five lights at once and says when each call came and when the answer ended, then how long everything
takes with the Python client, up to the model's closing words.
"""

import argparse
import asyncio
import json
import statistics
import tempfile
import time
from pathlib import Path

from websockets.asyncio.client import connect

import openpersist
from openpersist.server.app import Service
from openpersist.server.engine import LlamaCpp
from openpersist.server.store import FileStore

ROOMS = ["kitchen", "bathroom", "bedroom", "garage", "hall"]
ASK = f"Turn on the light in each of these rooms, with one call each, all at once: {', '.join(ROOMS)}."
RULES = "You look after a house. When everything is done, say so in one short sentence."


async def times(address: str, tools: list) -> tuple[list[float], float, list[str]]:
    async with connect(f"{address}/v1/realtime") as socket:

        async def send(type: str, **fields) -> None:
            await socket.send(json.dumps({"type": type, **fields}))

        text = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": ASK}]}
        await send("session.update", session={"instructions": RULES, "tools": tools})
        await send("conversation.item.create", item=text)
        await send("response.create")
        began, calls, rooms = time.monotonic(), [], []
        async for message in socket:
            event = json.loads(message)
            if event["type"] == "response.function_call_arguments.done":
                calls.append(time.monotonic() - began)
                rooms.append(json.loads(event["arguments"])["room"])
            elif event["type"] == "response.done":
                return calls, time.monotonic() - began, rooms


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("url", help="of llama.cpp")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--takes", type=float, default=0.3, help="seconds that each function takes")
    args = parser.parse_args()
    lit = []

    async def light(room: str) -> str:
        """Turn on the light in a room"""
        await asyncio.sleep(args.takes)
        lit.append(room)
        return "on"

    with tempfile.TemporaryDirectory() as folder:
        engine = LlamaCpp(args.url, "test")
        await engine.prepare()
        store = FileStore(Path(folder) / "sessions.db")
        await store.open()
        async with Service([engine], store).serve("127.0.0.1", 0) as server:
            address = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            tools = [openpersist.client.tools.tool(light).describe()]
            await times(address, tools)  # so that the model server knows the start of the prompt
            seen = [await times(address, tools) for _ in range(args.rounds)]
            whole = []
            for _ in range(args.rounds):
                lit.clear()
                began = time.monotonic()
                async with openpersist.connect(server=address, tools=[light], instructions=RULES) as live:
                    await live.ask(ASK)
                whole.append((time.monotonic() - began, sorted(lit) == sorted(ROOMS)))
    for i, calls in enumerate(zip(*(calls for calls, _, _ in seen), strict=False), 1):
        print(f"call {i}: {statistics.median(calls):.2f} s")
    print(f"end of the answer: {statistics.median(end for _, end, _ in seen):.2f} s")
    print(f"all five rooms: {sum(sorted(rooms) == sorted(ROOMS) for *_, rooms in seen)} of {args.rounds}")
    print(
        f"with the client, functions of {args.takes} s: {statistics.median(t for t, _ in whole):.2f} s,",
        end=" ",
    )
    print(f"each room once in {sum(right for _, right in whole)} of {args.rounds}")


asyncio.run(main())
