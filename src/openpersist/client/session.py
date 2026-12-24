"""A live session from Python: frames, sound and text in, and text and calls to your functions out.

    async with openpersist.connect("gemma-4-12b", tools=[press], instructions="...") as live:
        live.watch(openpersist.screen)
        live.listen()
        print(await live.ask("Is the build done?"))

It connects again by itself when the connection breaks. Nothing you said is lost then, and no function of yours
is called twice for the same call.
"""

import asyncio
import base64
import hashlib
import json
import logging
import os
import random
import ssl
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from urllib.parse import urlencode, urlsplit

from websockets.asyncio.client import connect as open_socket
from websockets.exceptions import ConnectionClosed, InvalidMessage, InvalidStatus

from openpersist.client.devices import Microphone
from openpersist.client.tools import Tool, run, tool

log = logging.getLogger(__name__)

KEEP_TRYING = 120.0  # seconds to go on connecting again after the connection breaks
FIRST_PAUSE = 0.25  # seconds before the first new try; it doubles from there, up to 2
HERE = "ws://127.0.0.1:8080"  # where a server you run yourself is
LOCAL = ("localhost", "127.0.0.1", "::1")
MOST_EVENTS = 10_000  # kept for a program that is not reading them; the oldest go first
UNKNOWN = "unknown: the app was restarted, so this may or may not have happened. Check before doing it again"


class SessionError(Exception):
    """The session can't go on, or could not start."""


def headers(server: str, key: str | None) -> dict[str, str]:
    if not key:
        return {}
    if server.startswith("ws://") and urlsplit(server).hostname not in LOCAL:
        raise SessionError("a key must not be sent over an open connection; use a wss:// address")
    return {"Authorization": f"Bearer {key}"}


def proxy(server: str) -> bool | None:
    """Whether to go through the proxy that the environment names, if any. It can't reach this computer."""
    return None if urlsplit(server).hostname in LOCAL else True


def worth_retrying(e: Exception) -> bool:
    if isinstance(e, InvalidStatus):
        return e.response.status_code == 429 or e.response.status_code >= 500
    return not (isinstance(e, ConnectionClosed) and e.rcvd and 4000 <= e.rcvd.code < 5000)


@asynccontextmanager
async def connect(
    model: str = "",
    *,
    instructions: str | None = None,
    tools: Iterable[Callable | Tool] = (),
    server: str = "",
    key: str = "",
    session: str = "",
    rate: int = 24_000,
    pause: float | None = 0.5,
    early: float | None = None,
) -> AsyncIterator["LiveSession"]:
    """Opens a session, or picks up an earlier one if you give its id as `session`.

    Without a `model`, you get the server's first one.
    `server` and `key` come from OPENPERSIST_SERVER and OPENPERSIST_KEY if you leave them out. `rate` is the sample
    rate of what you give to `hear`. A `pause` in speech of this many seconds starts an answer; with None, only
    `answer` does. With `early`, the model can also call your functions while someone is still speaking: it is asked
    again after this many seconds of new speech, such as 0.3.
    """
    if early is not None and pause is None:
        raise ValueError("early needs a pause, because something has to end what is said")
    server = server or os.environ.get("OPENPERSIST_SERVER", HERE)
    known = {t.name: t for t in map(tool, tools)}
    turns = None if pause is None else {"type": "server_vad", "silence_duration_ms": int(pause * 1000)}
    if early is not None:
        turns["early_response_ms"] = int(early * 1000)
    settings = {
        "type": "realtime",
        "tools": [t.describe() for t in known.values()],
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": rate}, "turn_detection": turns}},
    }
    if instructions is not None:
        settings["instructions"] = instructions
    live = LiveSession(
        server.rstrip("/"), key or os.environ.get("OPENPERSIST_KEY", ""), model, session, settings, known
    )
    running = asyncio.create_task(live._run())
    try:
        await live._ready()
        yield live
    finally:
        for task in (running, *live._tasks):
            task.cancel()
        await asyncio.gather(running, *live._tasks, return_exceptions=True)


@dataclass(eq=False)
class Ask:
    item_id: str
    answer: asyncio.Future
    heard: bool = False  # whether the answer being written takes the question into account


class LiveSession:
    def __init__(
        self, server: str, key: str, model: str, session: str, settings: dict, tools: dict[str, Tool]
    ):
        self.id, self.model = session, model
        self._server, self._headers = server, headers(server, key)
        self._settings, self._tools = settings, tools
        self._rate = settings["audio"]["input"]["format"]["rate"]
        self._hears = True
        self._socket = None  # only while the session is ready to be used
        self._connected = asyncio.Event()
        self._began = False
        self._failure: Exception | None = None
        self._tasks: list[asyncio.Task] = []

        self._events: asyncio.Queue[dict | None] = asyncio.Queue()
        self._asks: list[Ask] = []  # programs waiting in `ask`
        self._unsaved: dict[str, dict] = {}  # what was said and is not confirmed yet, by id
        self._owed = False  # whether an answer is still to come
        self._must_go_on = False  # whether the model still has to be told that our functions are done
        self._results: dict[str, str | None] = {}  # by call id; None while the function runs
        self._reported: set[str] = set()  # call ids whose results went out on this connection
        self._calls: asyncio.Queue[list[dict]] = asyncio.Queue()
        self._picture: Callable[[], bytes | Awaitable[bytes]] | None = None
        self._last_shown = ""
        self._no_picture = ""  # why the last one could not be taken
        self._seen = ""  # the newest frame given to `see`, because the server doesn't save it
        self._showing = asyncio.Lock()

    # What you use

    async def say(self, text: str, *pictures: bytes, answer: bool = True) -> None:
        """Says something in writing, with pictures if you like, and asks for an answer unless told not to."""
        await self._say(_message(text, pictures))
        if answer:
            await self.answer()

    async def _say(self, item: dict) -> None:
        self._unsaved[item["id"]] = item  # sent again after a lost connection, until the server confirms it
        await self._send("conversation.item.create", item=item)

    async def answer(self) -> None:
        """Asks for an answer now. After `say` and after speech, one comes by itself."""
        self._owed = True
        await self._send("response.create")

    async def ask(self, text: str, *pictures: bytes) -> str:
        """Says something and waits for the model to answer in words, once it has made all its calls."""
        item = _message(text, pictures)
        ask = Ask(item["id"], asyncio.get_running_loop().create_future())
        self._asks.append(ask)
        try:
            await self._say(item)
            await self.answer()
            return await ask.answer
        finally:
            self._asks.remove(ask)

    async def see(self, picture: bytes) -> None:
        """Shows a new frame, as a JPEG or PNG. The model looks at the newest one."""
        self._seen = _url(picture)
        await self._send("input_image_buffer.append", image=self._seen)

    async def hear(self, pcm: bytes) -> None:
        """Sends sound: 16-bit mono samples. What you send while the connection is broken is not heard."""
        if self._socket:
            await self._send("input_audio_buffer.append", audio=base64.b64encode(pcm).decode())

    def listen(self, device: int | str | None = None) -> None:
        """Lets it hear the microphone, until the session ends. `python -m sounddevice` lists others to choose from."""
        if not self._hears:
            raise SessionError(
                f"{self.model} takes no sound. Pick a model that does: GET /v1/models lists them"
            )
        self._start(self._listen(Microphone(self._rate, device)))

    def watch(self, picture: Callable[[], bytes | Awaitable[bytes]], every: float = 0.5) -> None:
        """Keeps showing the JPEG or PNG that `picture` returns, and always a fresh one after your functions ran.
        `openpersist.screen` is one for this computer's screen.

        `every` is in seconds. On a slow line it is less often, because each picture waits until the last has arrived."""
        if self._picture:
            raise SessionError("this session is already watching something")
        self._picture = picture
        self._start(self._watch(every))

    async def stop(self) -> None:
        """Stops the answer that is being written."""
        await self._send("response.cancel")

    async def change(self, instructions: str) -> None:
        """Gives it a new job partway through."""
        self._settings["instructions"] = instructions
        await self._send("session.update", session={"instructions": instructions})

    async def __aiter__(self) -> AsyncIterator[dict]:
        """Everything the server sends, as described in docs/protocol.md. Raises SessionError when it can't go on."""
        while True:
            event = await self._events.get()
            if event is None:
                self._events.put_nowait(None)  # for the next one who asks
                raise SessionError(str(self._failure)) from self._failure
            yield event

    # Staying connected

    async def _ready(self) -> None:
        await self._connected.wait()
        if self._failure:
            raise SessionError(str(self._failure)) from self._failure

    async def _run(self) -> None:
        self._start(self._work())
        try:
            await self._stay_connected()
        except Exception as e:  # noqa: BLE001
            self._failure = _explained(e)
            if isinstance(e, OSError) and not isinstance(e, ssl.SSLError) and not self._began:
                self._failure = SessionError(
                    f"there is no server at {self._server}. Start one with `openpersist up`, or set OPENPERSIST_SERVER"
                    " to the address of another"
                )
            for ask in self._asks:
                if not ask.answer.done():
                    ask.answer.set_exception(SessionError(str(self._failure)))
            self._events.put_nowait(None)
            self._connected.set()  # so that nobody waits for ever

    async def _stay_connected(self) -> None:
        give_up_at, pause = 0.0, FIRST_PAUSE
        while True:
            query = {k: v for k, v in (("model", self.model), ("session", self.id)) if v}
            try:
                async with open_socket(
                    f"{self._server}/v1/realtime?{urlencode(query)}",
                    additional_headers=self._headers,
                    proxy=proxy(self._server),
                    max_size=None,
                    open_timeout=10,
                    ping_interval=5,
                    ping_timeout=10,
                ) as socket:
                    receiving = asyncio.create_task(self._receive(socket))
                    try:
                        await receiving
                    finally:
                        receiving.cancel()
            except (ConnectionClosed, OSError, InvalidStatus, InvalidMessage) as e:
                now = time.monotonic()
                if self._socket:  # it was working until now
                    give_up_at, pause = now + KEEP_TRYING, FIRST_PAUSE
                    self._socket = None
                    self._connected.clear()
                if not self._began or now >= give_up_at or not worth_retrying(e):
                    raise
                log.info("connection lost (%s); picking the session up again", type(e).__name__)
            await asyncio.sleep(pause * random.uniform(0.5, 1))  # so that not everyone comes back at once
            pause = min(2 * pause, 2)

    async def _receive(self, socket) -> None:
        session = json.loads(await socket.recv())["session"]
        self.id, self.model = session["id"], session["model"]
        self._hears = "audio" in session.get("input_modalities", ["audio"])  # an older server doesn't say
        changed = {k: v for k, v in self._settings.items() if k in ("instructions", "tools", "audio")}
        if any(session.get(k) != v for k, v in changed.items()):
            await _send_on(socket, "session.update", session=self._settings)
            event = json.loads(await socket.recv())
            if event["type"] == "error":
                raise SessionError(event["error"]["message"])
        self._socket = socket
        self._reported.clear()
        await self._catch_up(socket, session["unconfirmed_calls"])
        self._began = True
        self._connected.set()
        async for message in socket:
            self._take(json.loads(message))
        raise ConnectionClosed(None, None)  # the server ended the session, and it can be picked up again

    async def _catch_up(self, socket, calls: list[dict]) -> None:
        """Tells the server what it missed, and asks again for an answer that never came."""
        self._last_shown = ""
        if self._seen and not self._picture:
            await _send_on(socket, "input_image_buffer.append", image=self._seen)
        for item in list(self._unsaved.values()):
            await _send_on(socket, "conversation.item.create", item=item)
        never_seen = [call for call in calls if call["call_id"] not in self._results]
        for call in calls:
            id = call["call_id"]
            if not self._began and id not in self._results:
                self._results[id] = UNKNOWN  # given to a program that is gone
            if self._results.get(id) is not None:
                await self._report(socket, id)
        if self._began and never_seen:  # they never got here, so they can still be carried out
            self._queue(never_seen)
        elif self._owed or calls:
            self._owed = self._must_go_on = True
            if all(self._results.get(call["call_id"]) is not None for call in calls):
                await self._go_on(socket)

    async def _send(self, type: str, **fields) -> None:
        """Waits while the connection is being made again."""
        while True:
            await self._ready()
            socket = self._socket
            try:
                return await _send_on(socket, type, **fields)
            except ConnectionClosed:
                if type in ("conversation.item.create", "response.create"):
                    return  # `_catch_up` sees to it
                while self._socket is socket:  # until `_stay_connected` has noticed too
                    await asyncio.sleep(0.01)

    # What comes in

    def _take(self, event: dict) -> None:
        match event["type"]:
            case "conversation.item.done":
                self._unsaved.pop(event["item"]["id"], None)
            case "response.created":
                for ask in self._asks:
                    ask.heard = ask.item_id not in self._unsaved
            case "input_audio_buffer.committed":
                self._owed = True
            case "response.done":
                self._answered(event["response"])
            case "error":
                log.warning("the server says: %s", event["error"]["message"])
        if self._events.qsize() >= MOST_EVENTS:
            self._events.get_nowait()
        self._events.put_nowait(event)

    def _answered(self, response: dict) -> None:
        if calls := [item for item in response["output"] if item["type"] == "function_call"]:
            self._queue(calls)
            return
        text = "".join(p["text"] for item in response["output"] for p in item["content"])
        details = response["status_details"] or {}
        if details.get("reason") == "turn_detected":
            return  # someone spoke, and gets an answer once they stop
        if not text and response["status"] == "completed" and (self._seen or self._picture):
            return  # it keeps watching, and an answer is still to come. With nothing to watch, that was all.
        self._owed = False
        for ask in self._asks:
            if not ask.heard or ask.answer.done():
                continue
            if response["status"] == "failed":
                ask.answer.set_exception(SessionError(details["error"]["message"]))
            else:
                ask.answer.set_result(text)

    # Your functions

    def _queue(self, calls: list[dict]) -> None:
        new = [call for call in calls if call["call_id"] not in self._results]
        self._results |= {call["call_id"]: None for call in new}
        self._owed = self._must_go_on = True
        if new:
            self._calls.put_nowait(new)

    async def _work(self) -> None:
        """Carries out calls one after another, then asks for the next answer."""
        while True:
            for call in await self._calls.get():
                known = self._tools.get(call["name"])
                output = await known.call(call["arguments"]) if known else "failed: there is no such function"
                self._results[call["call_id"]] = output
                await self._try(lambda socket, id=call["call_id"]: self._report(socket, id))
            if self._calls.empty():
                await self._try(self._go_on)

    async def _go_on(self, socket) -> None:
        if not self._must_go_on:
            return
        self._must_go_on = False
        if self._picture:
            await self._show(socket)
        await _send_on(socket, "response.create")

    async def _try(self, action: Callable[..., Awaitable]) -> None:
        """Does nothing without a connection, because `_catch_up` does the same once there is one."""
        if socket := self._socket:
            try:
                await action(socket)
            except ConnectionClosed:
                pass

    async def _report(self, socket, call_id: str) -> None:
        if call_id in self._reported:
            return
        self._reported.add(call_id)
        item = {"type": "function_call_output", "call_id": call_id, "output": self._results[call_id]}
        await _send_on(socket, "conversation.item.create", item=item)

    # What it hears and sees

    async def _listen(self, microphone) -> None:
        try:
            async for pcm in microphone:
                await self.hear(pcm)
        finally:
            microphone.close()

    async def _watch(self, every: float) -> None:
        while True:
            began = time.monotonic()
            if self._socket and not any(result is None for result in self._results.values()):
                await self._try(self._show_and_wait)
            await asyncio.sleep(max(0, began + every - time.monotonic()))

    async def _show_and_wait(self, socket) -> None:
        """Until the server has it. On a slow line, frames would otherwise queue up, with everything else behind them."""
        await self._show(socket)
        await (await socket.ping())

    async def _show(self, socket) -> None:
        async with self._showing:
            try:
                picture = await run(self._picture)
            except Exception as e:  # noqa: BLE001
                if str(e) != self._no_picture:  # said once, and not twice a second
                    log.warning("no picture: %s", e)
                self._no_picture = str(e)
                return
            self._no_picture = ""
            digest = hashlib.sha256(picture).hexdigest()
            if digest != self._last_shown:
                await _send_on(socket, "input_image_buffer.append", image=_url(picture))
                self._last_shown = digest

    def _start(self, work) -> None:
        self._tasks.append(asyncio.create_task(work))


def _message(text: str, pictures: Iterable[bytes]) -> dict:
    content = [{"type": "input_text", "text": text}]
    content += [{"type": "input_image", "image_url": _url(p)} for p in pictures]
    return {"id": f"item_{uuid.uuid4().hex}", "type": "message", "role": "user", "content": content}


async def _send_on(socket, type: str, **fields) -> None:
    await socket.send(json.dumps({"type": type, **fields}))


def _url(picture: bytes) -> str:
    kind = "png" if picture.startswith(b"\x89PNG") else "jpeg"
    return f"data:image/{kind};base64,{base64.b64encode(picture).decode()}"


def _explained(e: Exception) -> Exception:
    if isinstance(e, InvalidStatus):
        return SessionError((e.response.body or b"").decode(errors="replace").strip() or str(e))
    if isinstance(e, ConnectionClosed) and e.rcvd and e.rcvd.reason:
        return SessionError(e.rcvd.reason)
    return e
