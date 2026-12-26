"""Connects a browser window to a live session until the model says it is done."""

import asyncio
import base64
import hashlib
import json
import time
from collections.abc import Awaitable, Callable
from urllib.parse import urlencode

from playwright.async_api import Error as PlaywrightError
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidMessage, InvalidStatus

from openpersist.client.session import FIRST_PAUSE, KEEP_TRYING, SessionError, headers, proxy, worth_retrying

FRAME_EVERY = 0.5  # seconds between looks at the screen
RESEND_AFTER = 2.0  # an unchanged screen is sent again after this long, so a wrong "wait" gets another chance
SETTLE = 0.3  # seconds a page gets to react before we say whether it changed

Approve = Callable[[str, dict, str], Awaitable[bool]]


async def run(
    browser,
    goal: str | None,
    server: str,
    model: str,
    approve: Approve,
    on_event=lambda text: None,
    key: str | None = None,
    session: str = "",
) -> str:
    """Returns the session id. `approve(name, arguments, label)` is asked before any risky press.

    Connects again by itself when the connection breaks. Give `session` to pick up an earlier session.
    """
    authorization = headers(server, key)
    live = Live(browser, None, approve, on_event)
    live.session_id = session
    give_up_at, pause = 0.0, FIRST_PAUSE
    while True:
        said = {"model": model, "session": live.session_id, "app": "browser"}
        query = {name: value for name, value in said.items() if value}
        try:
            async with connect(
                f"{server}/v1/realtime?{urlencode(query)}",
                additional_headers=authorization,
                proxy=proxy(server),
                max_size=None,
                open_timeout=10,
                ping_interval=5,
                ping_timeout=10,
            ) as socket:
                live.socket = socket
                await live.begin(goal)
                await live.play()
                return live.session_id
        except (ConnectionClosed, OSError, InvalidStatus, InvalidMessage) as e:
            now = time.monotonic()
            if live.working:  # it was working until now
                give_up_at, pause, live.working = now + KEEP_TRYING, FIRST_PAUSE, False
            if not live.session_id or now >= give_up_at or not worth_retrying(e):
                raise
            on_event("connection lost; picking the session up again")
        await asyncio.sleep(pause)
        pause = min(2 * pause, 5)


class Live:
    def __init__(self, browser, socket, approve: Approve, on_event):
        self.browser, self.socket, self.approve, self.on_event = browser, socket, approve, on_event
        self.session_id = ""
        self._acting = asyncio.Lock()  # no frame is sent between an action and its result
        self._last_sent, self._last_time = "", 0.0
        self._last_call = ("", "")  # the last action we were given, and how it went
        self._began = False
        self.working = False  # whether the model has decided anything since the connection last broke

    async def send(self, type: str, **fields) -> None:
        await self.socket.send(json.dumps({"type": type, **fields}))

    async def set_goal(self, goal: str) -> None:
        await self.send("session.update", session={"instructions": goal})

    async def begin(self, goal: str | None) -> None:
        """Sets the goal of a new session, or tells a session that was picked up what it missed."""
        session = json.loads(await self.socket.recv())["session"]
        self.session_id, self._last_sent = session["id"], ""
        current, call = session["instructions"], session["unconfirmed_call"]
        if current is None and goal is None:
            raise SessionError("this session has no goal yet; give it one")
        if current is None or (goal and goal != current and not self._began):
            await self.set_goal(goal)
        # A new client can't know how the last action went. It says nothing, and the model is told to check.
        if call and self._began:
            call_id, output = self._last_call
            if call_id != call["call_id"]:
                output = "not done: the connection broke before the action arrived"
            await self._report(call["call_id"], output)
        if not self._began:
            self._began = self.working = True
            self.on_event(f"session {self.session_id}")

    async def play(self) -> None:
        """Shows the screen and carries out actions until the model says it is done."""
        showing = asyncio.create_task(self.show_forever())
        answering = asyncio.create_task(self.answer_until_done())
        try:
            finished, _ = await asyncio.wait({showing, answering}, return_when=asyncio.FIRST_COMPLETED)
            for task in finished:
                task.result()
        finally:
            for task in (showing, answering):
                task.cancel()
            await asyncio.gather(showing, answering, return_exceptions=True)

    async def _report(self, call_id: str, output: str) -> None:
        item = {"type": "function_call_output", "call_id": call_id, "output": output}
        await self.send("conversation.item.create", item=item)

    async def show_forever(self) -> None:
        while True:
            async with self._acting:
                try:
                    picture = await self.browser.picture()
                except PlaywrightError as e:
                    if self.browser.page.is_closed():
                        raise SessionError("the browser window was closed") from e
                    picture = None  # the page is changing; look again shortly
                if picture:
                    digest, now = hashlib.sha256(picture).hexdigest(), time.monotonic()
                    if digest != self._last_sent or now - self._last_time >= RESEND_AFTER:
                        image = "data:image/jpeg;base64," + base64.b64encode(picture).decode()
                        await self.send("input_image_buffer.append", image=image)
                        self._last_sent, self._last_time = digest, now
            await asyncio.sleep(FRAME_EVERY)

    async def answer_until_done(self) -> None:
        while True:
            event = json.loads(await self.socket.recv())
            self.working |= event["type"].startswith("response.")
            match event["type"]:
                case "session.created":
                    self.session_id = event["session"]["id"]
                case "error":
                    self.on_event(f"error: {event['error']['message']}")
                case "response.function_call_arguments.done":
                    name, arguments = event["name"], json.loads(event["arguments"])
                    async with self._acting:
                        self._last_call = (event["call_id"], "unknown: it was interrupted")
                        output = await self._do(name, arguments)
                        self._last_call = (event["call_id"], output)
                        self.on_event(f"{name} {event['arguments']}: {output}")
                        try:
                            await self._report(event["call_id"], output)
                        except ConnectionClosed:
                            if name != "done":
                                raise
                        self._last_sent = ""  # the model now needs a fresh look, changed or not
                    if name == "done":
                        return

    async def _do(self, name: str, arguments: dict) -> str:
        if name == "done":
            return "ok"
        try:
            label = await self.browser.risk(name, arguments)
            if label:
                if not await self.approve(name, arguments, label):
                    return "refused by the user; do not try this again"
                if await self.browser.risk(name, arguments) != label:  # the yes was for something else
                    return "not done: the screen changed while the user was deciding"
            before = await self.browser.picture()
            await self.browser.act(name, arguments)
            await asyncio.sleep(SETTLE)
            changed = await self.browser.picture() != before
            return "ok" if changed else "done, but the screen did not change"
        except PlaywrightError as e:
            return f"failed: {str(e).splitlines()[0][:200]}"
