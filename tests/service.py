"""A scripted model and a small client for the session service."""

import asyncio
import json
from contextlib import asynccontextmanager

from answers import WAIT

from openpersist import actions
from openpersist.server.app import Service
from openpersist.server.engine import ModelServer, Reply

IMAGE = "data:image/jpeg;base64,"


class ScriptedEngine(ModelServer):
    """Answers decisions from a list, then waits. Notes get a fixed answer."""

    model = "test"

    def __init__(self, *answers, note="noted"):
        self.answers, self.note, self.notes = list(answers), note, 0
        self.decisions, self.patterns, self.customers = [], [], set()

    async def complete(self, messages, max_tokens, pattern=None, customer="", session=""):
        self.customers.add(customer)
        if pattern == actions.NOTE:
            self.notes += 1
            return Reply(self.note)
        self.decisions.append(messages)
        self.patterns.append(pattern)
        answer = self.answers.pop(0) if self.answers else WAIT
        if isinstance(answer, Exception):
            raise answer
        return Reply(answer)


@asynccontextmanager
async def serving(*engines, store, port=0, app="browser", **options):
    async with Service(engines, store, **options).serve("127.0.0.1", port) as server:
        address = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/realtime?model=test"
        yield f"{address}&app={app}" if app else address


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


async def answer(socket, call, output="ok"):
    item = {"type": "function_call_output", "call_id": call["call_id"], "output": output}
    await send(socket, "conversation.item.create", item=item)
