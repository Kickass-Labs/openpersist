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

from openpersist.client.devices import Microphone, differs
from openpersist.client.tools import Tool, run, tool

try:
    from openpersist.client import rtc
except ImportError:  # openpersist[webrtc] is not installed
    rtc = None

log = logging.getLogger(__name__)

KEEP_TRYING = 120.0  # seconds to go on connecting again after the connection breaks
OPEN_TIMEOUT = 10  # seconds
AGAIN_TIMEOUT = 5  # once it has worked, because a request sent while the network was away may never arrive
TRIES = 3  # how often WebRTC may fail in a row once it has worked
FIRST_PAUSE = 0.25  # seconds before the first new try; it doubles from there, up to 2
HERE = "ws://127.0.0.1:8080"  # where a server you run yourself is
LOCAL = ("localhost", "127.0.0.1", "::1")
MOST_EVENTS = 10_000  # kept for a program that is not reading them; the oldest go first
LOOKED = {"frame_after": None}  # so that the server doesn't wait for a picture that never comes
MOST_HELD_BACK = 2  # calls in a row that don't run because the screen changed where they aimed
CHANGED_THERE = "not done: the screen changed at that place before it could happen. Look at it again"
UNKNOWN = "unknown: the app was restarted, so this may or may not have happened. Check before doing it again"

CALLED_OFF = "not carried out: the app stopped this answer"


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
    language: str = "",
    one_at_a_time: bool = False,
    screens: int | None = None,
    transport: str = "websocket",
) -> AsyncIterator["LiveSession"]:
    """Opens a session, or picks up an earlier one if you give its id as `session`.

    Without a `model`, you get the server's first one.
    `server` and `key` come from OPENPERSIST_SERVER and OPENPERSIST_KEY if you leave them out. `rate` is the sample
    rate of what you give to `hear`. A `pause` in speech of this many seconds starts an answer; with None, only
    `answer` does. With `early`, the model can also call your functions while someone is still speaking: it is asked
    again after this many seconds of new speech, such as 0.3. `language`, such as "de", helps to write speech down;
    without it, the server finds out which one is spoken. With `one_at_a_time`, the model calls one function, sees what
    came of it, and only then calls the next. Each call then begins sooner.
    With `screens=1`, it sees only the newest screen, and not the ones before: it clicks more exactly and sooner, but
    forgets what is no longer shown.
    """
    if transport not in ("websocket", "webrtc"):
        raise ValueError('transport must be "websocket" or "webrtc"')
    if transport == "webrtc" and rtc is None:
        raise SessionError("WebRTC needs more packages; install openpersist[webrtc]")
    if early is not None and pause is None:
        raise ValueError("early needs a pause, because something has to end what is said")
    server = server or os.environ.get("OPENPERSIST_SERVER") or HERE
    known = {t.name: t for t in map(tool, tools)}
    turns = None if pause is None else {"type": "server_vad", "silence_duration_ms": int(pause * 1000)}
    if early is not None:
        turns["early_response_ms"] = int(early * 1000)
    settings = {
        "type": "realtime",
        "tools": [t.describe() for t in known.values()],
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": rate}, "turn_detection": turns}},
    }
    if language:
        settings["audio"]["input"]["transcription"] = {"language": language}
    if instructions is not None:
        settings["instructions"] = instructions
    if one_at_a_time:
        settings["parallel_tool_calls"] = False
    if screens is not None:
        settings["screens"] = screens
    live = LiveSession(
        server.rstrip("/"),
        key or os.environ.get("OPENPERSIST_KEY", ""),
        model,
        session,
        settings,
        known,
        transport,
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
        self,
        server: str,
        key: str,
        model: str,
        session: str,
        settings: dict,
        tools: dict[str, Tool],
        transport: str = "websocket",
    ):
        self.id, self.model = session, model
        self._server, self._headers = server, headers(server, key)
        self._settings, self._tools = settings, tools
        self.transport = transport  # the one in use
        self._failed_calls, self._called_once = 0, False  # over WebRTC; the first counts those in a row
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
        self._heard = False  # whether there was sound since the last `answer`
        self._must_go_on = False  # whether the model still has to be told that our functions are done
        self._results: dict[str, str | None] = {}  # by call id; None while the function runs
        self._aside: set[str] = (
            set()
        )  # calls that it keeps looking beside: they only report, or run in the background
        self._reported: set[str] = set()  # call ids whose results went out on this connection
        self._calls: asyncio.Queue[list[dict]] = asyncio.Queue()
        self._more_to_come = False  # whether the answer that these are from has not ended yet
        self._called_off: set[str] = set()  # calls that `stop` came before
        self._picture: Callable[[], bytes | Awaitable[bytes]] | None = None
        self._last_shown = ""
        self._no_picture = ""  # why the last one could not be taken
        self._seen = ""  # the newest frame given to `see`, because the server doesn't save it
        self._newest: bytes | None = None  # what was shown last, in either way
        self._decided_on: bytes | None = None  # the same when the answer that is being written began
        self._held_back = 0  # calls in a row that did not run because the screen changed where they aimed
        self._showing = asyncio.Lock()

    # What you use

    async def say(self, text: str, *pictures: bytes, answer: bool = True) -> None:
        """Says something in writing, with pictures if you like, and asks for an answer unless told not to."""
        await self._say(_message(text, pictures))
        if answer:
            await self.answer()

    async def _say(self, item: dict) -> None:
        self._unsaved[item["id"]] = item  # sent again after a lost connection, until the server confirms it
        await self._send("conversation.item.create", item=item, event_id=item["id"])

    async def answer(self) -> None:
        """Asks for an answer now. After `say` and after speech, one comes by itself."""
        self._owed = True
        if self._heard and self._settings["audio"]["input"]["turn_detection"] is None:
            await self._send("input_audio_buffer.commit")  # nothing else says that this was all
        self._heard = False
        if self._picture and not self._last_shown:  # else the model would answer without having seen anything
            await self._try(self._show_first)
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
        self._seen, self._newest = _url(picture), picture
        await self._send("input_image_buffer.append", image=self._seen)

    async def hear(self, pcm: bytes) -> None:
        """Sends sound: 16-bit mono samples. What you send while the connection is broken is not heard."""
        if self._socket:
            self._heard = True
            await self._send("input_audio_buffer.append", audio=base64.b64encode(pcm).decode())

    def listen(self, device: int | str | None = None) -> None:
        """Lets it hear the microphone, until the session ends. `python -m sounddevice` lists others to choose from."""
        if not self._hears:
            raise SessionError(
                f"{self.model} takes no sound. Pick a model that does: GET /v1/models lists them"
            )
        self._start(self._listen(Microphone(self._rate, device)))

    def watch(self, picture: Callable[[], bytes | Awaitable[bytes]], every: float | None = None) -> None:
        """Keeps showing the JPEG or PNG that `picture` returns, and always a fresh one after your functions ran.
        `openpersist.screen` is one for this computer's screen.

        `every` is in seconds: 0.5 for pictures and 0.1 for video over WebRTC, unless you say otherwise. On a slow line it
        is less often, because each picture waits until the last has arrived."""
        if self._picture:
            raise SessionError("this session is already watching something")
        self._picture = picture
        self._start(self._watch(every))

    async def stop(self) -> None:
        """Stops the answer that is being written, and what it called that hasn't begun yet."""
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
                async with self._open(f"{self._server}/v1/realtime?{urlencode(query)}") as socket:
                    receiving = asyncio.create_task(self._receive(socket))
                    try:
                        await receiving
                    finally:
                        receiving.cancel()
            except (ConnectionClosed, OSError, InvalidStatus, InvalidMessage) as e:
                if self._give_up_calling(e):
                    continue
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

    def _open(self, address: str):
        timeout = AGAIN_TIMEOUT if self._began else OPEN_TIMEOUT
        if self.transport == "webrtc":
            rate = self._settings["audio"]["input"]["format"]["rate"]
            return rtc.call(address, self._headers, rate, timeout, proxied=proxy(self._server) is True)
        return open_socket(
            address,
            additional_headers=self._headers,
            proxy=proxy(self._server),
            max_size=None,
            open_timeout=timeout,
            ping_interval=5,
            ping_timeout=10,
        )

    def _give_up_calling(self, e: Exception) -> bool:
        """Whether to go on over a WebSocket. Some networks let nothing else through."""
        if self.transport != "webrtc" or self._socket or not isinstance(e, OSError):
            return False
        if self._called_once and not isinstance(e, rtc.NoCall):
            return False  # once it has worked, a server that can't be reached is just away
        self._failed_calls += 1
        if self._failed_calls < (TRIES if self._called_once else 1):
            return False
        log.warning("WebRTC can't connect here, so this session uses a WebSocket")
        self.transport = "websocket"
        return True

    async def _receive(self, socket) -> None:
        session = json.loads(await socket.recv())["session"]
        self.id, self.model = session["id"], session["model"]
        self._hears = "audio" in session.get("input_modalities", ["audio"])  # an older server doesn't say
        changed = {
            k: v
            for k, v in self._settings.items()
            if k in ("instructions", "tools", "parallel_tool_calls", "screens", "audio")
        }
        if any(session.get(k) != v for k, v in changed.items()):
            await _send_on(socket, "session.update", session=self._settings)
            event = json.loads(await socket.recv())
            if event["type"] == "error":
                raise SessionError(event["error"]["message"])
        self._socket = socket
        if self.transport == "webrtc":
            self._failed_calls, self._called_once = 0, True
        self._reported.clear()
        await self._catch_up_aside(socket, session.get("running_calls", []))
        await self._catch_up(socket, session["unconfirmed_calls"])
        self._began = True
        self._connected.set()
        async for message in socket:
            self._take(json.loads(message))
        raise ConnectionClosed(None, None)  # the server ended the session, and it can be picked up again

    async def _catch_up(self, socket, calls: list[dict]) -> None:
        """Tells the server what it missed, and asks again for an answer that never came."""
        self._last_shown, self._more_to_come = "", False
        if self._seen and not self._picture:
            await _send_on(socket, "input_image_buffer.append", image=self._seen)
        for item in list(self._unsaved.values()):
            await _send_on(socket, "conversation.item.create", item=item, event_id=item["id"])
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

    async def _catch_up_aside(self, socket, calls: list[dict]) -> None:
        """The same for what runs in the background, which no answer waits for."""
        for call in calls:
            id = call["call_id"]
            if id not in self._results and self._began:
                self._run_aside(call)  # it never got here
            elif self._results.setdefault(id, None if self._began else UNKNOWN) is not None:
                await self._report(socket, id)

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
                self._decided_on = self._newest
                for ask in self._asks:
                    ask.heard = ask.item_id not in self._unsaved
            case "input_audio_buffer.committed":
                self._owed = True
            case "response.function_call_arguments.done":  # the next one may still be on its way
                self._more_to_come = True
                self._queue([{name: event[name] for name in ("call_id", "name", "arguments")}])
            case "response.done":
                self._more_to_come = False
                self._answered(event["response"])
            case "error":
                log.warning("the server says: %s", event["error"]["message"])
                self._refused(event["error"])
        if self._events.qsize() >= MOST_EVENTS:
            self._events.get_nowait()
        self._events.put_nowait(event)

    def _refused(self, error: dict) -> None:
        """Something that was said, such as a text that is too long. No answer to it will come."""
        id = error.get("event_id")
        self._unsaved.pop(id, None)
        for ask in self._asks:
            if ask.item_id == id and not ask.answer.done():
                ask.answer.set_exception(SessionError(error["message"]))

    def _answered(self, response: dict) -> None:
        calls = [item for item in response["output"] if item["type"] == "function_call"]
        details = response["status_details"] or {}
        if calls and details.get("reason") != "client_cancelled":
            self._queue(calls)
            return
        if calls:
            self._called_off |= {call["call_id"] for call in calls}
            self._must_go_on = False
        text = "".join(p["text"] for item in response["output"] for p in item.get("content", ()))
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
        new = [
            call | {"decided_on": self._decided_on} for call in calls if call["call_id"] not in self._results
        ]
        self._results |= {call["call_id"]: None for call in new}
        self._aside |= {c["call_id"] for c in new if c["name"] in self._tools and self._tools[c["name"]].once}
        for call in filter(self._is_background, new):
            self._run_aside(call)
        self._owed = self._must_go_on = True
        self._calls.put_nowait(
            [call for call in new if not self._is_background(call)]
        )  # also if there are none, because the model may be waiting to go on

    def _is_background(self, call: dict) -> bool:
        return call["name"] in self._tools and self._tools[call["name"]].background

    def _run_aside(self, call: dict) -> None:
        """Nothing waits for it, and the server sees to it that the model tells the result."""
        self._results[call["call_id"]] = None
        self._aside.add(call["call_id"])
        self._start(self._carry_out(call))

    async def _work(self) -> None:
        """Carries out calls one after another, then asks for the next answer."""
        while True:
            for call in await self._calls.get():
                await self._carry_out(call)
            if self._calls.empty() and not self._more_to_come:
                await self._try(self._go_on)

    async def _carry_out(self, call: dict) -> None:
        known = self._tools.get(call["name"])
        if call["call_id"] in self._called_off:
            output = CALLED_OFF
        elif not known:
            output = "failed: there is no such function"
        elif known.aims and await self._has_changed(known.aims, call):
            output = CHANGED_THERE
        else:
            output = await known.call(call["arguments"])
        self._results[call["call_id"]] = output
        await self._try(lambda socket: self._report(socket, call["call_id"]))

    async def _has_changed(self, size: tuple[float, float], call: dict) -> bool:
        """Whether the screen is not the same any more where a call aims."""
        before = call.get("decided_on")
        try:
            now = await run(self._picture) if self._picture else self._newest
            place = json.loads(call["arguments"])
            changed = bool(before and now) and await asyncio.to_thread(
                differs, before, now, place["x"] / size[0], place["y"] / size[1]
            )
        except Exception as e:  # noqa: BLE001
            log.warning("not checked whether the screen changed before %s: %s", call["name"], e)
            changed = False
        # Something that moves all the time, such as a video, must not keep it from ever being pressed.
        self._held_back = self._held_back + 1 if changed and self._held_back < MOST_HELD_BACK else 0
        return self._held_back > 0

    async def _go_on(self, socket) -> None:
        if not self._must_go_on:
            return
        self._must_go_on = False
        more = await self._show(socket, must=True) if self._picture else LOOKED
        await _send_on(socket, "response.create", **more)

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

    async def _watch(self, every: float | None) -> None:
        while True:
            began = time.monotonic()
            pause = every if every is not None else 0.1 if self.transport == "webrtc" else 0.5
            if self._socket and not any(
                result is None and id not in self._aside for id, result in self._results.items()
            ):
                await self._try(self._show_and_wait)
            await asyncio.sleep(max(0, began + pause - time.monotonic()))

    async def _show_and_wait(self, socket) -> None:
        """Until the server has it. On a slow line, frames would otherwise queue up, with everything else behind them."""
        await self._show(socket)
        await (await socket.ping())

    async def _show_first(self, socket) -> None:
        """A camera can take longer than the first question."""
        if not (self.transport == "webrtc" and socket.filmed):
            await self._show(socket, first=True)

    async def _show(self, socket, must: bool = False, first: bool = False) -> dict:
        """Returns what the server has to know to wait for this picture, or that there is nothing to wait for."""
        async with self._showing:
            if first and self._last_shown:  # by `_watch`, in the meantime
                return LOOKED
            taken = time.perf_counter()
            try:
                picture = self._newest = await run(self._picture)
                if self.transport == "webrtc":
                    await socket.film(picture, taken)
                    if socket.filmed or not (must or socket.lacks_a_picture):
                        return socket.frame_after(taken)
            except ConnectionClosed:
                raise
            except Exception as e:  # noqa: BLE001
                if str(e) != self._no_picture:  # said once, and not twice a second
                    log.warning("no picture: %s", e)
                self._no_picture = str(e)
                return LOOKED
            self._no_picture = ""
            digest = hashlib.sha256(picture).hexdigest()
            if digest != self._last_shown:
                await _send_on(socket, "input_image_buffer.append", image=_url(picture))
                self._last_shown = digest
        return LOOKED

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
