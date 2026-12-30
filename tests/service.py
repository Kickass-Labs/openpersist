"""A scripted model and a small client for the session service."""

import asyncio
import json
from contextlib import asynccontextmanager

from openpersist.server.app import Service
from openpersist.server.engine import ModelServer

IMAGE = "data:image/jpeg;base64,"


class Quiet(ModelServer):
    """A model that has nothing to say."""

    model = "test"

    def __init__(self):
        self.customers = set()

    async def stream(self, messages, tools, customer="", session="", **options):
        self.customers.add(customer)
        yield "Ok."


@asynccontextmanager
async def serving(*engines, store, port=0, **options):
    async with Service(engines, store, **options).serve("127.0.0.1", port) as server:
        yield f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/realtime?model=test"


async def send(socket, type, **fields):
    await socket.send(json.dumps({"type": type, **fields}))


async def receive(socket):
    return json.loads(await asyncio.wait_for(socket.recv(), 5))


async def begin(socket, goal="a goal"):
    created = await receive(socket)
    await send(socket, "session.update", session={"instructions": goal})
    assert (await receive(socket))["type"] == "session.updated"
    return created["session"]["id"]


async def show(socket, name):
    await send(socket, "input_image_buffer.append", image=IMAGE + name)


async def look(socket, name):
    """Shows a picture, asks about it, and returns the last event of the answer."""
    await show(socket, name)
    await send(socket, "response.create")
    while (event := await receive(socket))["type"] not in ("response.done", "error"):
        pass
    return event


async def answer(socket, call, output="ok"):
    item = {"type": "function_call_output", "call_id": call["call_id"], "output": output}
    await send(socket, "conversation.item.create", item=item)
