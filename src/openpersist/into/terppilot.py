"""TerpPilot's brain in a live session of openpersist. `openpersist connect terppilot` puts this file into TerpPilot.

TerpPilot sends a model the whole conversation with every question. Here the session keeps it, so only what is new goes
over the line, and a connection that breaks is picked up where it was. All else is TerpPilot's: its rules, its steps and
its questions before anything risky.
"""

import asyncio
import os
import queue
import threading
import time
import uuid
from urllib.parse import urlencode

import aiohttp
from brain import OpenBrain
from line import Down

LONGEST = 20_000  # letters in one text
WRITES = 4096  # tokens in one answer, at most
TRIES = 3  # times that a question is asked which nothing came back for


class Lost(Exception):
    """The connection broke."""


def item(role, content, **more):
    """A message as TerpPilot keeps it, as one of the session."""
    if role == "assistant":
        return {
            "type": "message",
            "role": role,
            "content": [{"type": "output_text", "text": content}],
            **more,
        }
    parts = []
    for part in [{"type": "text", "text": content}] if isinstance(content, str) else content:
        if part["type"] == "image_url":
            parts.append({"type": "input_image", "image_url": part["image_url"]["url"]})
        else:
            text = part["text"]
            parts += [
                {"type": "input_text", "text": text[i : i + LONGEST]} for i in range(0, len(text), LONGEST)
            ]
    return {"type": "message", "role": role, "content": parts, **more}


class LiveBrain(OpenBrain):
    def __init__(self, model, system, address, effort="", context=None, sees=True):
        self.loop = asyncio.new_event_loop()
        super().__init__(model, system, address, None, effort, context, sees, client=self)
        self.url = address.replace("http", "ws", 1) + "/realtime"
        self.socket = self.http = self.events = self.reader = None
        self.session = ""
        threading.Thread(target=self.loop.run_forever, daemon=True, name="openpersist").start()

    def read(self, t):
        """Asks the newest question, and gives `t` the answer as it comes."""
        if self.dead:
            raise RuntimeError("stopped")
        # With a name of its own, a question that the session already had when the connection broke is not in it twice.
        question = item(**self.talk[-1], id=f"terp_{uuid.uuid4().hex[:20]}")
        for tried in range(1, TRIES + 1):
            pieces = queue.SimpleQueue()  # so that TerpPilot hears them on its own thread
            answer = asyncio.run_coroutine_threadsafe(self.exchange(question, pieces.put), self.loop)
            answer.add_done_callback(lambda _, end=pieces.put: end(None))
            for piece in iter(pieces.get, None):
                t.add(piece)
            try:
                return answer.result()
            except (Lost, aiohttp.ClientError, OSError) as e:
                if self.dead:
                    raise RuntimeError("stopped") from e
                if t.out:  # its first steps were already carried out, so it must not begin again
                    raise RuntimeError("connection closed in the middle of the answer") from e
                if tried == TRIES:
                    raise Down(f"Nothing answers at {self.where}. Is it running?") from e
                time.sleep(tried - 1)

    async def exchange(self, question, heard):
        try:
            if self.socket is None or self.socket.closed:
                await self.open()
            await self.send("conversation.item.create", item=question)
            # It answers in words that TerpPilot reads, and calls no functions. The window is in the question.
            response = {"tool_choice": "none", "max_output_tokens": WRITES}
            await self.send("response.create", response=response, frame_after=None)
            if self.dropped:  # just before it was asked
                await self.stop()
            await self.answered(heard)
        except BaseException:
            if self.socket is not None:  # what still comes would be taken for the next answer
                await self.stop()
                await self.socket.close()
            raise

    async def answered(self, heard):
        said, trouble = False, ""
        while True:
            event = await self.event(self.most)
            kind = event["type"]
            if kind == "response.output_text.delta" and not self.dropped:
                said = True
                heard(event["delta"])
            elif kind == "error":
                trouble = event["error"]["message"]
            elif kind == "response.done":
                break
        response = event["response"]
        if usage := response.get("usage"):
            cached = (usage.get("input_token_details") or {}).get("cached_tokens", 0)
            self.spent(usage["input_tokens"], cached, usage["output_tokens"])
        if not self.dropped and (response["status"] == "failed" or not said):
            raise Down(f"{self.name} gave no answer. {trouble}".strip())

    async def open(self):
        if self.http is None:
            self.http = aiohttp.ClientSession(trust_env=self.url.startswith("wss:"))
        key = os.environ.get("OPENPERSIST_KEY", "")
        asked = {"session": self.session} if self.session else {"model": self.name}
        try:
            self.socket = await self.http.ws_connect(
                f"{self.url}?{urlencode(asked)}",
                headers={"Authorization": f"Bearer {key}"} if key else {},
                heartbeat=20,
                max_msg_size=0,
            )
        except aiohttp.WSServerHandshakeError as e:
            if e.status in (401, 403):
                raise Down(f"{self.where} did not accept the key in OPENPERSIST_KEY.") from e
            if e.status != 404:
                raise
            if not self.session:
                raise Down(f"{self.where} has no model called {self.name}.") from e
            self.session = ""  # it is gone there, and TerpPilot still has the conversation
            return await self.open()
        # Read all the time, also between questions, because that is what answers the server's pings.
        self.events = asyncio.Queue()
        self.reader = asyncio.create_task(self.receive(self.socket, self.events))
        created = await self.event(30)
        if not self.session:
            settings = {
                "type": "realtime",
                "output_modalities": ["text"],
                "instructions": self.rules[:LONGEST],
            }
            await self.send("session.update", session=settings)
            if self.rules[LONGEST:]:
                await self.send("conversation.item.create", item=item("system", self.rules[LONGEST:]))
            for message in self.talk[1:-1]:
                await self.send("conversation.item.create", item=item(**message))
            self.session = created["session"]["id"]

    @staticmethod
    async def receive(socket, events):
        async for message in socket:
            events.put_nowait(message.json())
        events.put_nowait(None)

    async def send(self, type, **fields):
        try:
            await self.socket.send_json({"type": type, **fields})
        except ConnectionError as e:
            raise Lost from e

    async def event(self, seconds):
        try:
            event = await asyncio.wait_for(self.events.get(), seconds)
        except TimeoutError as e:
            raise Down(f"{self.name} took too long to answer.") from e
        if event is None:
            raise Lost
        return event

    def slipped(self):
        """The form that TerpPilot can hold a model to belongs to another protocol."""

    def drop(self):
        before, kept = self.dropped, super().drop()
        if self.dropped and not before and self.socket is not None:
            asyncio.run_coroutine_threadsafe(self.stop(), self.loop)
        return kept

    async def stop(self):
        try:
            await self.send("response.cancel")
        except Lost:
            pass

    def kill(self):
        if not self.dead:
            self.dead = True
            asyncio.run_coroutine_threadsafe(self.end(), self.loop)

    close = kill

    async def end(self):
        if self.socket is not None:
            await self.socket.close()
        if self.http is not None:
            await self.http.close()
        self.loop.call_later(1, self.loop.stop)  # once what still waits has heard of it
