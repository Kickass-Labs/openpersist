"""Conversations with a model in live sessions of openpersist. `openpersist connect` puts this file into agents that
have no live connection of their own.

Such an agent sends the whole conversation with every question. Here a session keeps it: only what is new goes over the
line, and what the agent has dropped is taken out. All else is the agent's.
"""

import asyncio
import json
import queue
import ssl
import threading
import uuid
from urllib.parse import urlencode

import certifi
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

LONGEST = 20_000  # letters in one text
SILENCE = 120  # seconds without a word before we give up
IDLE = 300  # seconds that a session is kept for the next question


class Failed(RuntimeError):
    """Why there is no answer, in words for the user."""

    status = None  # what the server refused the connection with


class Chat:
    """One conversation. Its messages are like those of OpenAI's chat completions, without functions."""

    def __init__(self, address: str, model: str, key: str = ""):
        self.address, self.model, self.key = address.rstrip("/"), model, key
        self.socket = self.loop = self.timer = None
        self.busy = False
        self.usage = {}
        self.cut = False  # the last answer was longer than allowed

    async def ask(self, messages, most=4096):
        """Gives the answer to `messages` in pieces, as it is written."""
        self.busy, self.usage, self.cut = True, {}, False
        if self.timer:
            self.timer.cancel()
        whole = done = False
        try:
            for again in (True, False):
                try:
                    whole = False
                    await self._agree(messages)
                    whole = True
                    async for piece in self._answer(most):
                        again = False
                        yield piece
                    done = True
                    return
                except (ConnectionClosed, OSError) as e:
                    self._leave()
                    if not again:  # it may have done what it already wrote, so it must not begin anew
                        raise Failed(f"The connection to {self.address} broke.") from e
        finally:
            self.busy = False
            if not done and self.socket:
                if whole:
                    await self._stop()
                else:
                    self._leave()
            if self.socket:
                self.timer = asyncio.get_running_loop().call_later(IDLE, self._leave)

    async def _agree(self, messages):
        """Makes the session hold exactly these messages."""
        await self._ready()
        messages = _split(messages)
        rules = messages.pop(0)[1][0]["text"] if messages and messages[0][0] == "system" else ""
        if rules != self.rules:
            session = {"type": "realtime", "output_modalities": ["text"], "instructions": rules}
            await self._send("session.update", session=session)
            self.rules = rules
        same = 0
        for (_, held), message in zip(self.held, messages, strict=False):
            if held != message:
                break
            same += 1
        while len(self.held) > same:
            await self._send("conversation.item.delete", item_id=self.held.pop()[0])
        for role, content in messages[same:]:
            id = f"chat_{uuid.uuid4().hex[:20]}"
            self.held.append((id, (role, content)))
            item = {"type": "message", "role": role, "content": content, "id": id}
            await self._send("conversation.item.create", item=item)

    async def _ready(self):
        if self.loop is not asyncio.get_running_loop():
            self.socket = None
        if self.socket is None:
            await self._open()
        while self.answering:
            await self._event()

    async def _answer(self, most):
        asked = f"ask_{uuid.uuid4().hex[:20]}"
        response = {"tool_choice": "none", "max_output_tokens": most}
        self.answering = True
        await self._send("response.create", response=response, frame_after=None, event_id=asked)
        text, trouble = "", ""
        while self.answering:
            event = await self._event()
            if event["type"] == "response.output_text.delta":
                text += event["delta"]
                yield event["delta"]
            elif event["type"] == "error":
                trouble = event["error"]["message"]
                if event["error"].get("event_id") == asked:
                    self.answering = False
        response = event.get("response", {"status": "failed"})
        self.usage = response.get("usage") or {}
        self.cut = response["status"] == "incomplete"
        if response["status"] in ("failed", "cancelled") or not text:
            raise Failed(f"{self.model} gave no answer. {trouble}".strip())
        if self.held and self.held[-1][1] is None:
            self.held[-1] = (self.held[-1][0], _message("assistant", text))

    async def _event(self):
        try:
            event = json.loads(await asyncio.wait_for(self.socket.recv(), SILENCE))
        except asyncio.TimeoutError as e:  # noqa: UP041 - another one before Python 3.11
            self._leave()
            raise Failed(f"{self.model} took too long to answer.") from e
        self._note(event)
        if event["type"] == "response.done":
            self.answering = False
        return event

    def _note(self, event):
        """What the model wrote is in the session too, also when nobody waits for it."""
        if event["type"] == "response.output_item.added":
            self.held.append((event["item"]["id"], None))

    async def _open(self):
        url = f"{self.address.replace('http', 'ws', 1)}/realtime?{urlencode({'model': self.model})}"
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        if url.startswith("wss:"):  # some Pythons on a Mac don't know where its certificates are
            more = {"ssl": ssl.create_default_context(cafile=certifi.where())}
        else:  # a proxy can't reach this computer
            more = {"proxy": None}
        try:
            self.socket = await connect(url, additional_headers=headers, max_size=None, **more)
        except InvalidStatus as e:
            status = e.response.status_code
            why = {
                401: "did not accept the key",
                403: "did not accept the key",
                404: f"has no model called {self.model}",
            }
            failed = Failed(f"{self.address} {why.get(status, f'answered {status}')}.")
            failed.status = status
            raise failed from e
        except OSError as e:
            raise Failed(f"Nothing answers at {self.address}. Is openpersist running?") from e
        self.loop = asyncio.get_running_loop()
        self.rules, self.held, self.answering = "", [], False

    async def _send(self, type, **fields):
        await self.socket.send(json.dumps({"type": type, **fields}))

    async def _stop(self):
        """Nobody waits for the rest of the answer. It is taken out before the next question."""
        if self.answering:
            try:
                await self._send("response.cancel")
            except ConnectionClosed:
                self._leave()

    def _leave(self):
        if self.socket:
            self.socket.transport.abort()
            self.socket = None


def _message(role, text):
    return role, [{"type": "output_text" if role == "assistant" else "input_text", "text": text}]


def _split(messages):
    """The messages as a session takes them: the rules first, and no text longer than allowed."""
    split = []
    for message in messages:
        role, content = message["role"], message["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        parts = []
        for part in content:
            if part["type"] == "image_url":
                parts.append({"type": "input_image", "image_url": part["image_url"]["url"]})
            elif part["text"]:
                kind, text = "output_text" if role == "assistant" else "input_text", part["text"]
                parts += [{"type": kind, "text": text[i : i + LONGEST]} for i in range(0, len(text), LONGEST)]
        if role == "system":
            split += [(role, [part]) for part in parts]
        elif parts:
            split.append((role, parts))
    return split


_chats = {}


def free_chat(address, model, key=""):
    """One that nobody is asking at the moment."""
    chats = _chats.setdefault((address, model, key), [])
    chat = next((chat for chat in chats if not chat.busy), None)
    if chat is None:
        chats.append(chat := Chat(address, model, key))
    return chat


# For agents that don't use asyncio

_loop = None


def stream(messages, address, model, key="", most=4096, about=None):
    """Gives the answer to `messages` in pieces, on the thread that asks. `about` is told how it went."""

    async def ask():
        chat = free_chat(address, model, key)
        async for piece in chat.ask(messages, most):
            yield piece
        if about is not None:
            about.update(cut=chat.cut, usage=chat.usage)

    return from_thread(ask())


def _loop_for_threads():
    global _loop
    if _loop is None:
        _loop = asyncio.new_event_loop()
        threading.Thread(target=_loop.run_forever, daemon=True, name="openpersist").start()
    return _loop


def from_thread(parts):
    """What an asynchronous generator gives, on a thread that knows nothing of asyncio."""
    pieces = queue.SimpleQueue()

    async def pass_on():
        try:
            async for piece in parts:
                pieces.put(piece)
        finally:
            await parts.aclose()

    answer = asyncio.run_coroutine_threadsafe(pass_on(), _loop_for_threads())
    answer.add_done_callback(lambda _: pieces.put(None))
    try:
        yield from iter(pieces.get, None)
        answer.result()
    finally:
        answer.cancel()
