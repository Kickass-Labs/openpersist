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
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from websockets.asyncio.client import connect as open_socket
from websockets.exceptions import ConnectionClosed, InvalidMessage, InvalidStatus

from openpersist.client.devices import WIDEST, Microphone, differs, size_of, typed
from openpersist.client.line import Hearing, Pulse
from openpersist.client.playback import Playback, Speakers
from openpersist.client.tools import Tool, prefers_pixels, run, tool

try:
    from openpersist.client import rtc
except ImportError:  # openpersist[webrtc] is not installed
    rtc = None

log = logging.getLogger(__name__)

KEEP_TRYING = 86_400.0  # seconds to go on connecting again after the connection breaks
SOON, SELDOM = (
    120,
    10,
)  # seconds of trying every 2 seconds, and how long it waits between two tries after that
OPEN_TIMEOUT = 10  # seconds
AGAIN_TIMEOUT = 5  # once it has worked, because a request sent while the network was away may never arrive
TRIES = 3  # how often WebRTC may fail in a row once it has worked
FIRST_PAUSE = 0.25  # seconds before the first new try; it doubles from there, up to 2
HERE = "ws://127.0.0.1:8080"  # where a server you run yourself is
LOCAL = ("localhost", "127.0.0.1", "::1")
MOST_EVENTS = 10_000  # kept for a program that is not reading them; the oldest go first
LOOKED = {"frame_after": None}  # so that the server doesn't wait for a picture that never comes
MOST_SHOWN = 20  # pictures that are kept to compare a click with
MOST_HELD_BACK = 2  # calls in a row that don't run because the screen changed where they aimed
CHANGED_THERE = "not done: the screen changed at that place before it could happen. Look at it again"
UNKNOWN = "unknown: the app was restarted, so this may or may not have happened. Check before doing it again"

STARTED = "started, and it runs in the background. You are told when it has ended"
STILL_RUNNING = "it is already running with these arguments. You are told when it has ended"
MOST_SAID = 19_000  # characters of what came of a function in the background, which goes out as a message
CALLED_OFF = "not carried out: the app stopped this answer"
TALKED_OVER = "not carried out: the user spoke up first"
LATE = 3.0  # seconds without a connection after which a call that never got here is out of date
TOO_LATE = "not carried out: the connection broke before this arrived, and the screen may have changed since"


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
    session: str | os.PathLike = "",
    rate: int = 24_000,
    pause: float | None = 0.5,
    early: float | None = None,
    language: str = "",
    one_at_a_time: bool = False,
    screens: int | None = None,
    notes: bool = True,
    duplex: bool = False,
    voice: str = "",
    temperature: float | None = None,
    reasoning: str = "",
    transport: str = "websocket",
) -> AsyncIterator["LiveSession"]:
    """Opens a session, or picks up an earlier one if you give its id as `session`.

    Without a `model`, you get the server's first one. If `session` is a `Path`, the id is kept in that file: the first
    time, it starts a session, and after that your program goes on in the same one.
    `server` and `key` come from OPENPERSIST_SERVER and OPENPERSIST_KEY if you leave them out. `rate` is the sample
    rate of what you give to `hear`. A `pause` in speech of this many seconds starts an answer; with None, only
    `answer` does. With `early`, the model can also call your functions while someone is still speaking: it is asked
    again after this many seconds of new speech, such as 0.3. `language`, such as "de", helps to write speech down;
    without it, the server finds out which one is spoken. With `one_at_a_time`, the model calls one function, sees what
    came of it, and only then calls the next. Each call then begins sooner.
    With `screens=1`, it sees only the newest screen, and not the ones before: it clicks more exactly and sooner, but
    forgets what is no longer shown.
    With `notes=False`, it doesn't read openpersist's notes on when to act and when to wait while it watches or listens.
    With `duplex`, speaking or `say` doesn't stop the model. What was said joins the answer that is being written, and is
    answered while your functions still run.
    With a `voice`, answers come as speech: "F1" to "F5" are higher ones, and "M1" to "M5" lower ones. `speak` plays it,
    and stops when someone talks over it.
    `temperature` is 0 if you leave it out. The model thinks as little as it can, unless `reasoning` is "low", "medium" or
    more, which takes seconds.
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
    if not notes:
        settings["notes"] = False
    if duplex:
        settings["duplex"] = True
    if voice:
        settings["output_modalities"] = ["audio"]
        settings["audio"]["output"] = {"voice": voice}
    if temperature is not None:
        settings["temperature"] = temperature
    if reasoning:
        settings["reasoning"] = {"effort": reasoning}
    file = Path(session) if isinstance(session, os.PathLike) else None
    if file:
        session = file.read_text(encoding="utf-8").strip() if file.exists() else ""
    live = LiveSession(
        server.rstrip("/"),
        key or os.environ.get("OPENPERSIST_KEY", ""),
        model,
        session,
        settings,
        known,
        transport,
    )
    live._may_be_new = file is not None
    running = asyncio.create_task(live._run())
    try:
        await live._ready()
        if file and live.id != session:
            file.write_text(live.id, encoding="utf-8")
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
    since: int = 0  # how much of that answer was there before it did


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
        self._may_be_new = (
            False  # whether to start another session if the server doesn't know this one any more
        )
        self._failure: Exception | None = None
        self._tasks: list[asyncio.Task] = []

        self._events: asyncio.Queue[dict | None] = asyncio.Queue()
        self._asks: list[Ask] = []  # programs waiting in `ask`
        self._unsaved: dict[str, dict] = {}  # what was said and is not confirmed yet, by id
        self._owed = False  # whether an answer is still to come
        self._heard = False  # whether there was sound since the last `answer`
        turns = settings["audio"]["input"]["turn_detection"]
        self._hearing = Hearing(self._rate, bool(turns))
        self._sounding = asyncio.Lock()
        self._early = bool(turns and "early_response_ms" in turns)
        self._duplex = settings.get("duplex", False)
        self._playback: Playback | None = None  # what is played of the answers
        self._talking = False  # whether someone speaks, and gets an answer once they stop
        self._word_at = 0.0  # when the server last sent something
        self._must_go_on = False  # whether the model still has to be told that our functions are done
        self._results: dict[str, str | None] = {}  # by call id; None while the function runs
        self._aside: set[str] = set()  # calls that only report something, so it keeps looking while they run
        self._beside: set[tuple[str, str]] = set()  # what runs in the background, with its arguments
        self._reported: set[str] = set()  # call ids whose results went out on this connection
        self._calls: asyncio.Queue[list[dict]] = asyncio.Queue()
        self._more_to_come = False  # whether the answer that these are from has not ended yet
        self._answering = False  # whether an answer is being written
        self._text = ("", "")  # the id of the text that is being written, and how much of it came
        self._items: deque[str] = deque(maxlen=100)  # the last that we were told of
        self._called_off: dict[str, str] = {}  # calls that something came before, and what the model is told
        self._running = ""  # the call that is being carried out
        self._stopping = False  # whether the server may not know yet that everything is to stop
        self._picture: Callable[[], bytes | Awaitable[bytes]] | None = None
        self._last_shown = b""
        self._bare = False  # whether the server takes pictures as they are
        self._no_picture = ""  # why the last one could not be taken
        self._seen = b""  # the newest frame given to `see`, because the server doesn't save it
        self._newest: bytes | None = None  # what was shown last, in either way
        self._decided_on: bytes | None = None  # the same when the answer that is being written began
        self._shown: dict[
            str, bytes
        ] = {}  # the last few that were sent as pictures, by what the server calls them
        self._size: tuple[int, int] | None = None  # of the pictures, if places are asked for in their pixels
        self._size_then: tuple[int, int] | None = None  # the same when the answer that is being written began
        self._held_back = 0  # calls in a row that did not run because the screen changed where they aimed
        self._showing = asyncio.Lock()

    # What you use

    async def say(self, text: str, *pictures: bytes, answer: bool = True) -> None:
        """Says something in writing, with pictures if you like, and asks for an answer unless told not to."""
        if pictures and not self._newest:
            await self._ask_for_pixels(pictures[-1])
        await self._say(_message(text, pictures))
        if answer:
            await self.answer()

    async def _say(self, item: dict) -> None:
        if self._duplex and item["role"] == "user":
            self._call_off_waiting()
        self._unsaved[item["id"]] = item  # sent again after a lost connection, until the server confirms it
        await self._send("conversation.item.create", item=item, event_id=item["id"])

    async def answer(self) -> None:
        """Asks for an answer now. After `say` and after speech, one comes by itself."""
        self._owed = True
        if self._heard and self._settings["audio"]["input"]["turn_detection"] is None:
            self._hearing.add(None)  # nothing else says that this was all
            await self._try(self._sound)
        self._heard = False
        if self._picture and not self._last_shown:  # else the model would answer without having seen anything
            await self._try(self._show_first)
        await self._send("response.create")

    async def ask(self, text: str, *pictures: bytes) -> str:
        """Says something and waits for the model to answer in words, once it has made all its calls."""
        if pictures and not self._newest:
            await self._ask_for_pixels(pictures[-1])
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
        await self._ask_for_pixels(picture)
        self._seen = self._newest = picture
        while True:
            await self._ready()
            socket = self._socket
            try:
                return await self._send_picture(socket, picture)
            except ConnectionClosed:
                while self._socket is socket:  # until `_stay_connected` has noticed too
                    await asyncio.sleep(0.01)

    async def hear(self, pcm: bytes) -> None:
        """Sends sound: 16-bit mono samples. While the connection is broken, the last minute is kept for later."""
        if self._failure:
            raise SessionError(str(self._failure)) from self._failure
        self._heard = True
        self._hearing.add(pcm)
        await self._try(self._sound)

    async def _sound(self, socket) -> None:
        async with self._sounding:  # so that it stays in order
            while socket is self._socket and (piece := self._hearing.next()):
                if piece.pcm is None:
                    await _send_on(socket, "input_audio_buffer.commit")
                else:
                    audio = base64.b64encode(piece.pcm).decode()
                    await _send_on(socket, "input_audio_buffer.append", audio=audio)

    def listen(self, device: int | str | None = None) -> None:
        """Lets it hear the microphone, until the session ends. `python -m sounddevice` lists others to choose from."""
        if not self._hears:
            raise SessionError(
                f"{self.model} takes no sound. Pick a model that does: GET /v1/models lists them"
            )
        self._start(self._listen(Microphone(self._rate, device)))

    def speak(self, device: int | str | None = None) -> None:
        """Plays the answers aloud, until the session ends. It stops as soon as someone speaks, and the model is told how
        much was heard. Next to an open microphone, use headphones: otherwise it hears itself."""
        if "output_modalities" not in self._settings:
            raise SessionError('to have answers spoken, connect with a voice, such as voice="F1"')
        if self._playback:
            raise SessionError("this session is speaking already")
        self._playback = Playback()
        speakers = Speakers(self._playback, device)

        async def until_the_end() -> None:
            try:
                await asyncio.Event().wait()
            finally:
                speakers.close()

        self._start(until_the_end())

    def read(self) -> None:
        """Lets it read what is typed into the terminal, line by line, until the session ends."""
        self._start(self._read())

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
        waiting = [id for id, result in self._results.items() if result is None and id not in self._aside]
        self._called_off |= {id: CALLED_OFF for id in waiting if id != self._running}
        if waiting:
            self._must_go_on = False
            if not self._answering:  # else the end of that answer says so
                self._owed = False
                for ask in self._asks:
                    if ask.heard and not ask.answer.done():
                        ask.answer.set_result("")
        self._stopping = self._socket is not None
        await self._send("response.cancel")
        self._be_quiet()

    async def change(self, instructions: str) -> None:
        """Gives it a new job partway through."""
        self._settings["instructions"] = instructions
        await self._send("session.update", session={"instructions": instructions})

    async def __aiter__(self) -> AsyncIterator[dict]:
        """Everything the server sends, as described in docs/protocol.md, and `disconnected` and `connected` around a
        break. Raises SessionError when it can't go on."""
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
        broke_at, pause = 0.0, FIRST_PAUSE
        while True:
            query = {k: v for k, v in (("model", self.model), ("session", self.id)) if v}
            if self.transport == "websocket":
                query["alive"] = 1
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
                if self._may_be_new and self.id and not self._began and _is_gone(e):
                    log.warning("the server doesn't know the saved session any more, so this is a new one")
                    self.id = ""
                    continue
                now = time.monotonic()
                if self._socket:  # it was working until now
                    broke_at, pause = now, FIRST_PAUSE
                    self._socket, self._answering, self._talking = None, False, False
                    self._stopping = False
                    self._connected.clear()
                    self._pass_on({"type": "disconnected"})
                if not self._began or now >= broke_at + KEEP_TRYING or not worth_retrying(e):
                    raise
                log.info("connection lost (%s); picking the session up again", type(e).__name__)
            await asyncio.sleep(pause * random.uniform(0.5, 1))  # so that not everyone comes back at once
            pause = min(2 * pause, 2 if time.monotonic() - broke_at < SOON else SELDOM)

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
            compression=None,  # pictures are packed already, and trying again takes 10 ms each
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
        pulse = Pulse(socket)
        try:
            await self._receive_from(socket, pulse)
        finally:
            pulse.stop()

    async def _receive_from(self, socket, pulse: Pulse) -> None:
        async def receive() -> dict:
            while pulse.is_sign(message := await socket.recv()):
                pass
            return json.loads(message)

        session = (await receive())["session"]
        self.id, self.model = session["id"], session["model"]
        self._bare = self.transport == "websocket" and session.get("takes_bare_pictures", False)
        self._hears = "audio" in session.get("input_modalities", ["audio"])  # an older server doesn't say
        changed = {
            k: v
            for k, v in self._settings.items()
            if k in ("instructions", "tools", "parallel_tool_calls", "screens", "audio")
        }
        if any(session.get(k) != v for k, v in changed.items()):
            await _send_on(socket, "session.update", session=self._settings)
            event = await receive()
            if event["type"] == "error":
                raise SessionError(event["error"]["message"])
        lost, missed = await self._look_back(socket, receive, session["last_item_id"])
        for id in lost:
            await _send_on(socket, "conversation.item.delete", item_id=id)
        # The server answers by itself once it has heard all of it.
        speaking = bool(self._hearing.talks() and self._settings["audio"]["input"]["turn_detection"])
        self._hearing.again()
        self._socket = socket
        if self.transport == "webrtc":
            self._failed_calls, self._called_once = 0, True
        self._reported.clear()
        if missed:
            self._complete(missed)
        await self._catch_up(socket, session["unconfirmed_calls"], speaking)
        if self._began:
            self._pass_on({"type": "connected"})
        self._began = True
        self._connected.set()
        if self._playback:  # what it was told of on the old connection
            self._playback.go_on()
        self._word_at = time.monotonic()
        async for message in socket:
            self._word_at = time.monotonic()
            if not pulse.is_sign(message):
                self._take(json.loads(message))
        raise ConnectionClosed(None, None)  # the server ended the session, and it can be picked up again

    async def _look_back(self, socket, receive, newest: str | None) -> tuple[list[str], dict | None]:
        """What the server only had as sound, which it lost with the connection, so that it has to be said again. And an
        answer in words that was complete before the line broke, or before anyone had noticed that."""

        async def look_up(id: str) -> dict | None:
            await _send_on(socket, "conversation.item.retrieve", item_id=id)
            while (event := await receive())["type"] not in ("conversation.item.retrieved", "error"):
                self._take(event)
            return event.get("item")

        last = None
        if self._began and newest and newest not in self._items:
            last = await look_up(newest)
        answer = last and last["type"] == "message" and last["role"] == "assistant"
        lost = []
        for id in self._hearing.talks():
            if (item := await look_up(id)) is None:
                continue  # it was still being said
            if any(part.get("transcript") for part in item["content"]):
                self._hearing.written(id)
            else:
                lost.append(id)
        if answer:  # from the sound itself
            for id in lost:
                self._hearing.written(id)
            lost.clear()
        return lost, last if answer and self._owed and last["status"] == "completed" else None

    def _complete(self, item: dict) -> None:
        """Passes on an answer that the line swallowed, or the rest of it."""
        text = "".join(map(_words, item["content"]))
        so_far = self._text[1] if self._text[0] == item["id"] else ""
        for ask in self._asks:
            ask.heard = ask.item_id not in self._unsaved
        about = {"item_id": item["id"], "content_index": 0}
        self._take({"type": "response.output_text.delta", **about, "delta": text.removeprefix(so_far)})
        self._take({"type": "response.output_text.done", **about, "text": text})
        response = {"id": "", "status": "completed", "status_details": None, "output": [item], "usage": None}
        self._take({"type": "response.done", "response": response})
        self._owed = bool(self._unsaved)  # what was said since

    async def _catch_up(self, socket, calls: list[dict], speaking: bool) -> None:
        """Tells the server what it missed, and asks again for an answer that never came."""
        self._last_shown, self._more_to_come = b"", False
        if self._seen and not self._picture:
            await self._send_picture(socket, self._seen)
        for item in list(self._unsaved.values()):
            await _send_on(socket, "conversation.item.create", item=item, event_id=item["id"])
        await self._sound(socket)
        never_seen = [call for call in calls if call["call_id"] not in self._results]
        if self._began and time.monotonic() - self._word_at > LATE:
            for call in never_seen:
                if not (call["name"] in self._tools and self._tools[call["name"]].once):
                    self._results[call["call_id"]] = TOO_LATE
            never_seen = [call for call in never_seen if call["call_id"] not in self._results]
        for call in calls:
            id = call["call_id"]
            if not self._began and id not in self._results:
                self._results[id] = UNKNOWN  # given to a program that is gone
            if self._results.get(id) is not None:
                await self._report(socket, id)
        if self._began and never_seen:  # they never got here, so they can still be carried out
            self._queue(never_seen)
        elif self._owed or calls:
            self._owed = True
            self._must_go_on = not speaking
            if all(self._results.get(call["call_id"]) is not None for call in calls):
                await self._go_on(socket)

    async def _send(self, type: str, **fields) -> None:
        """Waits while the connection is being made again."""
        while True:
            if self._began and not self._socket and type in ("conversation.item.create", "response.create"):
                if self._failure:
                    raise SessionError(str(self._failure)) from self._failure
                return  # `_catch_up` sees to it, and sending it again would ask twice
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
            case "response.output_audio.delta" if self._playback:
                self._playback.add(event["item_id"], base64.b64decode(event["delta"]))
            case "conversation.item.truncated" if self._playback:
                self._playback.drop(event["item_id"])
            case "output_audio_buffer.resume" if self._playback:
                self._playback.go_on()
            case "response.output_text.delta" | "response.output_audio_transcript.delta":
                before = self._text[1] if self._text[0] == event["item_id"] else ""
                self._text = event["item_id"], before + event["delta"]
            case "conversation.item.done":
                self._items.append(event["item"]["id"])
                self._unsaved.pop(event["item"]["id"], None)
            case "input_audio_buffer.speech_started":
                self._hearing.started(event["item_id"])
                self._listen_up()
                if not (self._early or self._duplex):
                    self._talked_over()
            case (
                "conversation.item.input_audio_transcription.completed"
                | "conversation.item.input_audio_transcription.failed"
            ):
                self._hearing.written(event["item_id"])
            case "response.created":
                self._answering = True
                self._decided_on, self._size_then = self._newest, self._size
                for ask in self._asks:
                    ask.heard, ask.since = ask.item_id not in self._unsaved, 0
            case "response.joined":
                for ask in self._asks:
                    if ask.item_id in event["item_ids"] and not ask.heard:
                        ask.heard, ask.since = True, event["output_from"]
            case "input_audio_buffer.committed":
                self._hearing.committed(event["item_id"])
                self._owed = True
                if self._duplex:
                    self._call_off_waiting()
                if self._talking:  # the server answers by itself now
                    self._talking = self._must_go_on = False
            case "response.function_call_arguments.done":  # the next one may still be on its way
                self._more_to_come = True
                call = {name: event[name] for name in ("call_id", "name", "arguments")}
                # The answer may have begun again with a newer picture, or waited for one.
                saw = self._shown.get(event.get("picture"), self._decided_on)
                self._queue([call | {"decided_on": saw}])
            case "response.done":
                self._more_to_come = self._answering = False
                if (event["response"]["status_details"] or {}).get("reason") == "client_cancelled":
                    self._stopping = False
                if event["response"]["status"] == "completed":
                    self._hearing.answered()
                self._answered(event["response"])
            case "error" if event["error"].get("code") == "response_cancel_not_active":
                self._stopping = False  # it was about calls whose answer had ended
            case "error":
                log.warning("the server says: %s", event["error"]["message"])
                self._refused(event["error"])
        self._pass_on(event)

    def _pass_on(self, event: dict) -> None:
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
            self._called_off |= {call["call_id"]: CALLED_OFF for call in calls}
            self._must_go_on = False

        def words(output: list[dict]) -> str:
            return "".join(map(_words, (part for item in output for part in item.get("content", ()))))

        text = words(response["output"])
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
                ask.answer.set_result(words(response["output"][ask.since :]))

    # Speaking

    def _listen_up(self) -> None:
        """Someone speaks, so what is playing stops. With `duplex` only until the server knows whether that was words."""
        if not self._playback:
            return
        if self._duplex:
            id, ms = self._playback.hold() or (None, 0)
            self._start(self._send("output_audio_buffer.paused", item_id=id, audio_end_ms=ms))
        else:
            self._be_quiet()

    def _be_quiet(self) -> None:
        if self._playback and (where := self._playback.clear()):
            id, ms = where
            self._start(
                self._send("conversation.item.truncate", item_id=id, content_index=0, audio_end_ms=ms)
            )

    # Your functions

    def _queue(self, calls: list[dict]) -> None:
        new = [
            {"decided_on": self._decided_on, "size": self._size_then} | call
            for call in calls
            if call["call_id"] not in self._results
        ]
        self._results |= {call["call_id"]: None for call in new}
        self._aside |= {c["call_id"] for c in new if c["name"] in self._tools and self._tools[c["name"]].once}
        self._owed = self._must_go_on = True
        if self._stopping:
            self._called_off |= {call["call_id"]: CALLED_OFF for call in new}
            self._owed = self._must_go_on = False
        self._calls.put_nowait(new)  # also if there are none, because the model may be waiting to go on

    def _talked_over(self) -> None:
        """Someone speaks up while calls wait for their turn. It may be "stop", so these don't begin any more."""
        self._talking = True
        self._call_off_waiting()

    def _call_off_waiting(self) -> None:
        for id, result in self._results.items():
            if result is None and id not in self._aside and id != self._running:
                self._called_off.setdefault(id, TALKED_OVER)

    async def _work(self) -> None:
        """Carries out calls one after another, then asks for the next answer."""
        while True:
            for call in await self._calls.get():
                known = self._tools.get(call["name"])
                if known and known.either and call["size"]:
                    call |= {"arguments": known.from_pixels(call["arguments"], *call["size"])}
                if call["call_id"] in self._called_off:
                    output = self._called_off[call["call_id"]]
                elif not known:
                    output = "failed: there is no such function"
                elif known.aims and await self._has_changed(known.aims, call):
                    output = CHANGED_THERE
                elif call["call_id"] in self._called_off:  # while the screen was looked at
                    output = self._called_off[call["call_id"]]
                elif known.background:
                    output = self._begin_beside(known, call["arguments"])
                else:
                    self._running = call["call_id"]
                    output = await known.call(call["arguments"])
                    self._running = ""
                self._results[call["call_id"]] = output
                await self._try(lambda socket, id=call["call_id"]: self._report(socket, id))
            if self._calls.empty() and not self._more_to_come:
                await self._try(self._go_on)

    def _begin_beside(self, tool: Tool, arguments: str) -> str:
        """Starts a function that the model doesn't wait for. Models like to repeat one that they see nothing of."""
        if (tool.name, arguments) in self._beside:
            return STILL_RUNNING
        self._beside.add((tool.name, arguments))
        self._start(self._run_beside(tool, arguments))
        return STARTED

    async def _run_beside(self, tool: Tool, arguments: str) -> None:
        output = await tool.call(arguments, MOST_SAID)
        self._beside.discard((tool.name, arguments))
        text = f"{tool.name} has ended. It was called with {arguments[:500]}, and this came of it:\n{output}"
        self._owed = True
        try:
            await self._say(_message(text, (), role="system"))
        except SessionError:
            return  # there is nobody to tell any more
        if not self._must_go_on:  # else an answer is asked for anyway, once the functions before it are done
            self._must_go_on = True
            await self._try(self._go_on)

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

    async def _ask_for_pixels(self, picture: bytes, socket=None) -> None:
        """For models that click more exactly that way. They have to know how large the picture is."""
        if not prefers_pixels(self.model) or not any(t.either for t in self._tools.values()):
            return
        size = await asyncio.to_thread(size_of, picture, WIDEST if self.transport == "webrtc" else None)
        if size in (None, self._size):
            return
        self._size = size
        tools = [(t.in_pixels(*size) if t.either else t).describe() for t in self._tools.values()]
        self._settings["tools"] = tools
        if socket:
            await _send_on(socket, "session.update", session={"tools": tools})
        else:
            await self._send("session.update", session={"tools": tools})

    async def _go_on(self, socket) -> None:
        if not self._must_go_on or self._talking:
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

    async def _read(self) -> None:
        async for line in typed():
            if line.strip():
                await self.say(line.strip())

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
                picture = await run(self._picture)
                await self._ask_for_pixels(picture, socket)
                self._newest = picture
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
            if picture != self._last_shown:
                await self._send_picture(socket, picture)
                self._last_shown = picture
        return LOOKED

    async def _send_picture(self, socket, picture: bytes) -> None:
        if self._bare and picture.startswith((b"\xff\xd8\xff", b"\x89PNG")):
            await socket.send(picture)
            return self._remember(_url(picture), picture)
        self._remember(url := _url(picture), picture)
        await _send_on(socket, "input_image_buffer.append", image=url)

    def _remember(self, url: str, picture: bytes) -> None:
        """So that a click can be compared with the picture that the model saw."""
        id = hashlib.sha256(url.encode()).hexdigest()[:16]
        self._shown.pop(id, None)
        self._shown[id] = picture
        if len(self._shown) > MOST_SHOWN:
            del self._shown[next(iter(self._shown))]

    def _start(self, work) -> None:
        self._tasks.append(asyncio.create_task(work))


def _is_gone(e: Exception) -> bool:
    return isinstance(e, InvalidStatus) and (e.response.body or b"").strip() == b"unknown session"


def _message(text: str, pictures: Iterable[bytes], role: str = "user") -> dict:
    content = [{"type": "input_text", "text": text}]
    content += [{"type": "input_image", "image_url": _url(p)} for p in pictures]
    return {"id": f"item_{uuid.uuid4().hex}", "type": "message", "role": role, "content": content}


def _words(part: dict) -> str:
    """Of a part of an answer, written or spoken."""
    return part.get("text") or part.get("transcript") or ""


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
