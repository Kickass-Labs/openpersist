"""The session service: one connection per live session, a WebSocket at /v1/realtime?model=NAME.

`POST /v1/realtime/calls?model=NAME` opens the same session over WebRTC, if that is installed; see rtc.py.

Adding `&session=ID` picks a saved session up again after a crash or a dropped connection. `GET /v1/models` lists the models.

A hosted service is built around this one. It brings its own `Door`, its own `Store` and more kinds of model servers.
"""

import asyncio
import json
import logging
import os
import re
import signal
import time
from collections import Counter
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from ipaddress import ip_address
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from openpersist.server import models
from openpersist.server.conversation import MAX_IMAGE_CHARS, Conversation
from openpersist.server.door import Door, Guest, OneKey, door
from openpersist.server.engine import Usage
from openpersist.server.metrics import metrics
from openpersist.server.store import FileStore, Store, TakenOver

try:
    from openpersist.server import rtc
except ModuleNotFoundError as e:
    if e.name not in ("av", "aiortc"):
        raise
    rtc = None  # everything else works without it

log = logging.getLogger(__name__)

CALLS = "/v1/realtime/calls"
MAX_OFFER = 200_000  # bytes
TO_CONNECT = 20  # seconds that a client has to connect after its offer was answered

COUNT_EVERY = 15  # seconds between telling the door what a guest used and asking if they may go on
FULL = "all sessions are in use; try again later"
GUEST_FULL = "you have reached your limit of sessions at once"
LOCAL = ("127.0.0.1", "localhost", "::1")
OFF = (None, "", "0", "false")  # an environment variable that is not used

PROTOCOL, KEY_PROTOCOL = "realtime", "openai-insecure-api-key."  # what web pages offer when they connect

# Reasons to close that a client should not answer by connecting again.
TAKEN_OVER, NOT_ALLOWED, IDLE = 4001, 4003, 4004

OPENAIS = r"gpt-([\w.]+-)*(realtime|audio)"  # its models for this kind of connection
MOVED = "the browser agent is an example now: examples/browser.py\n"


@dataclass
class Asked:
    """What a connection asked for, once checked."""

    guest: Guest
    engine: models.ModelServer
    session_id: str  # empty for a new session
    alive: bool = False  # whether it wants to be shown every second that we are there
    older_names: bool = False  # whether it knows events by the names of OpenAI's first version


@dataclass(eq=False)
class Open:
    guest: str
    model: str
    task: asyncio.Task | None = None
    ended: asyncio.Event = field(default_factory=asyncio.Event)


class Service:
    def __init__(
        self,
        engines: list[models.ModelServer],
        store: Store,
        door: Door | None = None,
        max_sessions: int = 4,
        max_frames: int = 6,
        keep_frames: int = 2,
        origins: Collection[str] = (),
    ):
        self.engines = {engine.model: engine for engine in engines}
        self.store, self.door = store, door or Door()
        self.origins = origins  # web pages that may connect without a key made for them
        self.max_sessions, self.max_frames, self.keep_frames = max_sessions, max_frames, keep_frames
        self._calls: set[asyncio.Task] = set()  # over WebRTC, those that are still connecting included
        self._udp = None  # the port that they share
        self._open: dict[object, Open] = {}  # by session id, or by connection until a new session has an id

    async def check(self, connection, request):
        answer = await self._check(connection, request)
        if answer is not None and answer.status_code >= 400:
            metrics.add("openpersist_refused_total", status=str(answer.status_code))
        origin = request.headers.get("Origin")
        if answer is not None and origin and urlsplit(request.path).path == CALLS:
            # A page may read any answer here, also why it was refused. Whether it may connect is decided above.
            answer.headers["Access-Control-Allow-Origin"] = origin
            answer.headers["Vary"] = "Origin"
        return answer

    async def _check(self, connection, request):
        """Refuses a request before it becomes a session, with a plain HTTP answer."""
        # websockets says it since 17. Older ones, which some agents insist on, refuse all but GET by themselves.
        method = getattr(request, "method", "GET")
        url = urlsplit(request.path)
        if url.path == "/health":
            return connection.respond(200, "ok\n")
        paths = {"/v1/realtime": "GET", "/v1/models": "GET", CALLS: "POST", **self.door.paths}
        if url.path not in paths:
            return connection.respond(404, "not found\n")
        if url.path == CALLS and method == "OPTIONS":  # browsers ask this before they send a key
            answer = connection.respond(204, "")
            answer.headers["Access-Control-Allow-Methods"] = "POST"
            asked = request.headers.get("Access-Control-Request-Headers", "")
            answer.headers["Access-Control-Allow-Headers"] = asked
            return answer
        if method != paths[url.path]:
            return connection.respond(405, f"use {paths[url.path]}\n")
        query = {name: values[0] for name, values in parse_qs(url.query).items()}

        guest = await self.door.who(_key(request))
        if guest is None:
            return connection.respond(401, "a working key is needed\n")
        # Browsers always send an Origin. Without this, any web page could open a session on this machine.
        origin = request.headers.get("Origin")
        if origin and origin not in self.origins and not guest.any_page:
            return connection.respond(403, "this web page may not connect; docs/web.md says how it can\n")
        if url.path in self.door.paths:
            status, answer = await self.door.answer(url.path, query, guest)
            return (
                connection.respond(status, answer) if isinstance(answer, str) else _json(connection, answer)
            )
        if url.path == "/v1/models":
            return _json(connection, self._models())
        if guest.stop:
            return connection.respond(403, f"{guest.stop}\n")

        if query.get("app"):
            return connection.respond(404, MOVED)
        model, session_id = (query.get(name, "") for name in ("model", "session"))
        if not model:  # that of the session, or else the first one here
            saved = await self.store.find(session_id, guest.name) if session_id else None
            model = saved[0] if saved else next(iter(self.engines))
        if model not in self.engines and re.match(
            OPENAIS, model
        ):  # some apps have the name written into them
            model = next(iter(self.engines))
        if model not in self.engines:
            return connection.respond(404, f"unknown model; this server has {', '.join(self.engines)}\n")
        asked = Asked(guest, self.engines[model], session_id)
        asked.older_names = asks_for_older_names(request)
        asked.alive = "alive" in query
        if session_id:
            saved = await self.store.find(session_id, guest.name)
            if saved is None:
                return connection.respond(404, "unknown session\n")
            saved_model, app = saved
            if app:  # saved by a version that still had the browser agent
                return connection.respond(404, MOVED)
            if saved_model != model:
                return connection.respond(409, f"this session belongs to the model {saved_model}\n")
        if full := self._full(asked):
            return connection.respond(503 if full == FULL else 429, f"{full}\n")
        if url.path == CALLS:
            return await self._take_call(connection, request, asked)
        connection.asked = asked
        if _is_here(connection, request):
            # Packing a picture and unpacking it takes 12 ms, and on one computer there is no line to save.
            connection.protocol.available_extensions = None

    async def _take_call(self, connection, request, asked: Asked):
        """Answers an offer to connect over WebRTC. The session begins once the connection is there."""
        servers = await self.door.ice() if rtc else None
        if servers is None:
            return connection.respond(501, "WebRTC is not set up here; use a WebSocket\n")
        if len(self._calls) >= 2 * self.max_sessions:  # those that are open, and as many that connect
            return connection.respond(503, f"{FULL}\n")
        hears = bool(asked.engine.hears or asked.engine.ears)
        call = rtc.Call(hears, rtc.ice_servers(servers), self._udp)
        call.asked = asked
        try:
            description = await call.answer(
                connection.body.decode(), _address(connection, request), _host(request)
            )
        except Exception:  # whatever is wrong with it, the client wrote it
            log.warning("an offer could not be answered", exc_info=True)
            await call.finish()
            return connection.respond(400, "the body must be the SDP offer of a WebRTC connection\n")
        task = asyncio.create_task(self._hold(call))
        self._calls.add(task)
        task.add_done_callback(self._calls.discard)
        answer = connection.respond(201, description)
        del answer.headers["Content-Type"]
        answer.headers["Content-Type"] = "application/sdp"
        return answer

    async def _hold(self, call) -> None:
        try:
            if await call.ready(TO_CONNECT):
                await self.handle(call)
        except asyncio.CancelledError:
            await call.close(1001, "the server is going away")
            raise
        finally:
            await call.finish()

    def _models(self) -> dict:
        data = []
        for engine in self.engines.values():
            takes = ["text", "image"] + ["audio"] * bool(engine.hears or engine.ears)
            servers = [engine] + [engine.ears] * bool(engine.ears)
            data.append(
                {
                    "id": engine.model,
                    "object": "model",
                    "input_modalities": takes,
                    "output_modalities": ["text"] + ["audio"] * bool(engine.voice),
                    "tools": engine.calls_tools,
                    "sent_to": sorted({server.company for server in servers} - {""}),
                }
            )
        return {"object": "list", "data": data}

    def _full(self, asked: Asked) -> str | None:
        others = [o for id, o in self._open.items() if id != asked.session_id]
        if len(others) >= self.max_sessions:
            return FULL
        most = asked.engine.max_sessions
        if most is not None and sum(o.model == asked.engine.model for o in others) >= most:
            return FULL
        most = asked.guest.max_sessions
        if most is not None and sum(o.guest == asked.guest.name for o in others) >= most:
            return GUEST_FULL

    async def handle(self, socket) -> None:
        asked: Asked = socket.asked
        # The old connection of a session often still looks alive when its client comes back.
        while old := self._open.get(asked.session_id):
            if old.task:
                old.task.cancel()
            await old.ended.wait()
        if full := self._full(asked):  # several connections can pass check() at the same moment
            await socket.close(1013, full)
            return
        slot, place = asked.session_id or socket, Open(asked.guest.name, asked.engine.model)
        self._open[slot] = place
        for server in (asked.engine, asked.engine.ears):
            if server:
                server.wake()
        try:
            if asked.session_id:
                saved = await self.store.take(asked.session_id)
            else:
                saved = await self.store.create(asked.engine.model, asked.guest.name)
                del self._open[slot]
                slot = saved.id
                self._open[slot] = place
            session = Conversation(
                socket, asked.engine, saved, asked.guest.name, self.max_frames, self.keep_frames
            )
            session.older_names = asked.older_names
            session.shows_life = asked.alive and isinstance(socket, ServerConnection)
            place.task = asyncio.create_task(session.run())
            metrics.add("openpersist_connections_total", kind="again" if asked.session_id else "new")
            code, reason = await self._run(session, place.task, asked)
        except ConnectionClosed:
            return
        except TakenOver:
            code, reason = TAKEN_OVER, "the session was opened on another connection"
        except Exception:
            log.exception("session failed")
            code, reason = 1011, "session failed"
        finally:
            del self._open[slot]
            place.ended.set()
        await socket.close(code, reason)

    async def _run(self, session, task: asyncio.Task, asked: Asked) -> tuple[int, str]:
        """Waits for the session to end while counting its time. Returns why it should be closed."""
        counted = worked = time.monotonic()

        async def count() -> None:
            nonlocal counted, worked
            now, used = time.monotonic(), session.used
            seconds, counted, session.used = now - counted, now, Usage()
            if used != Usage():
                worked = now
            await self.door.used(asked.guest, asked.engine.model, seconds, used)

        try:
            while not (await asyncio.wait({task}, timeout=COUNT_EVERY if self.door.watches else None))[0]:
                await count()
                guest = await self.door.still(asked.guest)
                if guest is None:
                    return NOT_ALLOWED, "your key was revoked"
                if guest.stop:
                    return NOT_ALLOWED, guest.stop
                if guest.max_idle is not None and counted - worked >= guest.max_idle:
                    return IDLE, "nothing happened for a while; open the session again to go on"
            if task.cancelled():
                raise TakenOver
            task.result()
            return 1000, ""
        finally:
            task.cancel()
            await asyncio.wait({task})
            if self.door.watches:
                await count()

    def sessions(self) -> dict[str, int]:
        """How many are open now, on each model."""
        count = Counter(place.model for place in self._open.values())
        return {name: count[name] for name in self.engines}

    @asynccontextmanager
    async def serve(self, host: str, port: int):
        async with self._listen(host, port) as server:
            if rtc:
                self._udp = rtc.Port(server.sockets[0].getsockname()[1])
            try:
                yield server
            finally:
                for task in self._calls:
                    task.cancel()
                await asyncio.gather(*self._calls, return_exceptions=True)
                if self._udp:
                    self._udp.close()

    def _listen(self, host: str, port: int):
        return serve(
            self.handle,
            host,
            port,
            process_request=self.check,
            create_connection=Connection,
            select_subprotocol=lambda _, offered: PROTOCOL if PROTOCOL in offered else None,
            max_size=MAX_IMAGE_CHARS + 10_000,
            ping_interval=5,
            ping_timeout=10,  # frees the place of a client that vanished without a word
        )


class Connection(ServerConnection):
    """A WebSocket, or a plain request to open a session over WebRTC. That one has a body, which `websockets` refuses."""

    body = b""
    _start: bytes | None = b""  # what came so far of the first request; None once it was passed on

    def data_received(self, data: bytes) -> None:
        if self._start is None:
            return super().data_received(data)
        self._start += data
        wanted = f"POST {CALLS}".encode()
        if not self._start.startswith(wanted[: len(self._start)]):
            return self._pass_on(self._start)
        head, end, body = self._start.partition(b"\r\n\r\n")
        if not end:
            if len(head) > MAX_OFFER:
                self._pass_on(head)
            return
        lines = head.split(b"\r\n")
        lengths = [line for line in lines if line.lower().startswith(b"content-length:")]
        length = lengths[0].partition(b":")[2].strip() if len(lengths) == 1 else b""
        if not length.isdigit() or int(length) > MAX_OFFER:
            return self._pass_on(self._start)  # which refuses it
        if len(body) >= int(length):
            self.body = body[: int(length)]
            self._pass_on(b"\r\n".join(line for line in lines if line not in lengths) + end)

    def _pass_on(self, data: bytes) -> None:
        self._start = None
        super().data_received(data)


def _address(connection, request) -> str:
    """Where a client is, as the proxy in front of us says, if there is one. Only good for finding a way to it."""
    first = request.headers.get("X-Forwarded-For", "").partition(",")[0].strip()
    try:
        return str(ip_address(first or connection.remote_address[0]))
    except ValueError:
        return ""


def _is_here(connection, request) -> bool:
    """Whether the client is on this computer, and not behind a proxy that is."""
    behind = any(name in request.headers for name in ("X-Forwarded-For", "Forwarded", "Via"))
    return not behind and _host(request) in LOCAL and (connection.remote_address or ("",))[0] in LOCAL


def _host(request) -> str:
    """What the client calls this machine, without the port."""
    try:
        return urlsplit("//" + request.headers.get("Host", "")).hostname or ""
    except ValueError:
        return ""


def _key(request) -> str:
    """Web pages can't set headers on a WebSocket, so they offer their key as a protocol, as OpenAI does it."""
    scheme, _, key = request.headers.get("Authorization", "").partition(" ")
    if scheme.lower() == "bearer":
        return key
    offered = [
        p.strip() for line in request.headers.get_all("Sec-WebSocket-Protocol") for p in line.split(",")
    ]
    return next((p.removeprefix(KEY_PROTOCOL) for p in offered if p.startswith(KEY_PROTOCOL)), "")


def asks_for_older_names(request) -> bool:
    return "realtime=v1" in request.headers.get_all("OpenAI-Beta")


def _json(connection, data: dict):
    return respond(connection, 200, json.dumps(data), "application/json")


def respond(connection, status: int, body: str, kind: str):
    answer = connection.respond(status, body)
    del answer.headers["Content-Type"]
    answer.headers["Content-Type"] = kind
    return answer


@asynccontextmanager
async def running(
    engines: list[models.ModelServer], store: Store, door: Door | None = None
) -> AsyncIterator[Service]:
    """The service, with its settings from the environment."""
    env = os.environ
    service = Service(
        engines,
        store,
        door,
        max_sessions=int(env.get("MAX_SESSIONS", 4)),
        max_frames=int(env.get("MAX_FRAMES", 6)),
        keep_frames=int(env.get("KEEP_FRAMES", 2)),
        origins=env.get("ORIGINS", "").split(),
    )
    service.door.ice_servers = env.get("ICE_SERVERS", "")
    await store.open()
    try:
        await service.door.open()
        async with service.serve(env.get("HOST", "127.0.0.1"), int(env.get("PORT", 8080))):
            yield service
    finally:
        for engine in engines:
            await engine.close()
            for helper in filter(None, (engine.ears, engine.voice)):
                await helper.close()
        await store.close()


async def until_stopped() -> None:
    stop = asyncio.Event()
    with suppress(NotImplementedError):  # Windows
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
    log.info("ready")
    await stop.wait()


def log_plainly() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # it logs every request


async def run() -> None:
    # Started like this by mistake, a service meant for customers would let everyone in and forget their sessions.
    if hosted := [name for name in ("REQUIRE_KEYS", "DATABASE_URL") if os.environ.get(name) not in OFF]:
        raise SystemExit(
            f"{' and '.join(hosted)} can't be used here: this service has no customers and no Postgres."
        )
    try:
        entry = door(os.environ.get("SERVER_KEY", ""))
        engines = models.load()
    except (ValueError, OSError) as e:
        raise SystemExit(str(e)) from e
    if not isinstance(entry, OneKey) and os.environ.get("HOST", LOCAL[0]) not in LOCAL:
        log.warning("anyone who can reach this server can use it; set SERVER_KEY to ask for a key")
    async with running(engines, FileStore(os.environ.get("SESSIONS_FILE", "sessions.db")), entry):
        await until_stopped()


def main() -> None:
    log_plainly()
    asyncio.run(run())


if __name__ == "__main__":
    main()
