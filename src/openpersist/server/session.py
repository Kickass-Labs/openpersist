"""One live session: frames stream in, the model decides on the newest one, actions stream out.

Event names follow OpenAI's Realtime API where it has one. `input_image_buffer.append` is ours, modelled on its
`input_audio_buffer.append`: input that streams in without asking for a reply each time.
"""

import asyncio
import json
import logging
import uuid
from collections import deque

from openpersist import actions
from openpersist.server.context import Context
from openpersist.server.engine import EngineError, Usage
from openpersist.server.store import SavedSession

log = logging.getLogger(__name__)

MAX_IMAGE_CHARS = 8_000_000
MAX_TEXT_CHARS = 2_000
# A small model can repeat itself forever. An action that already made up this many of the latest ones is left out
# of its choices until it has done other things. Some repeat for a good reason, such as "next month".
LATEST = 16
SAME = {"click": 6, "type": 4, "key": 10, "scroll": 10}
# A spot that did nothing this many times is left out sooner, for as long as the screen stays exactly the same.
MISSES = 2

UNKNOWN = (
    "unknown. The connection broke before the result arrived, so it may or may not have happened. "
    "Check the screen before you decide whether to repeat it"
)


class BadEvent(Exception):
    pass


class Session:
    def __init__(
        self,
        socket,
        engine,
        saved: SavedSession,
        customer: str = "",
        max_frames: int = 6,
        keep_frames: int = 2,
    ):
        self.socket, self.engine, self.saved, self.customer = socket, engine, saved, customer
        self.max_frames, self.keep_frames = max_frames, keep_frames
        self.id, self.model = saved.id, engine.model
        self.context: Context | None = None
        self._frame: str | None = None  # the newest frame not yet decided on; older ones are skipped
        self._frame_ready = asyncio.Event()
        self._call: tuple[str, actions.Action] | None = None  # the action whose result we are waiting for
        self._call_done = asyncio.Event()
        self._note: asyncio.Task | None = None
        self._acted = False  # until an action has worked, "done" means the model has not understood the task
        self._latest: deque[actions.Action] = deque(maxlen=LATEST)
        self._missed: list[actions.Action] = []  # presses that did nothing on the screen as it is now
        self._screen = ""
        self.used = Usage()  # tokens that are not counted for the customer yet
        self._unconfirmed = False  # the connection broke while we were waiting for the result of `_call`

    async def run(self) -> None:
        self._restore(await self.saved.events())
        await self.send("session.created", session=self._describe())
        deciding = asyncio.create_task(self._decide_forever())
        receiving = asyncio.create_task(self._receive_forever())
        try:
            finished, _ = await asyncio.wait({deciding, receiving}, return_when=asyncio.FIRST_COMPLETED)
            for task in finished:
                task.result()
        finally:
            tasks = [t for t in (deciding, receiving, self._note) if t]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.saved.end()

    async def send(self, type: str, **fields) -> None:
        await self.socket.send(json.dumps({"type": type, "event_id": f"event_{uuid.uuid4().hex}", **fields}))

    def _describe(self) -> dict:
        """What a client needs to know when it connects, whether the session is new or picked up again."""
        call = None
        if self._call:
            call_id, action = self._call
            call = {"call_id": call_id, "name": action.name, "arguments": action.arguments_json}
        goal = self.context.goal if self.context else None
        return {"id": self.id, "model": self.model, "instructions": goal, "unconfirmed_call": call}

    # Picking up a saved session

    def _restore(self, events: list[tuple[str, dict]]) -> None:
        """Rebuilds what the model is told from the saved events. The screen comes fresh from the client."""
        for kind, data in events:
            match kind:
                case "goal" if self.context is None:
                    self.context = Context(data["text"], self.max_frames, self.keep_frames)
                case "goal":
                    self.context.goal = data["text"]
                    self.context.remember(f"The user changed the task to: {data['text']}")
                case "note":
                    self.context.remember(data["text"])
                case "action":
                    action = actions.Action(data["name"], data["arguments"])
                    self._latest.append(action)
                    self._call = (data["call_id"], action)
                case "result":
                    self.context.remember(_result(self._call[1], data["output"]))
                    self._acted |= data["output"] == "ok"
                    self._call = None
        self._unconfirmed = self._call is not None

    # Receiving

    async def _receive_forever(self) -> None:
        async for message in self.socket:
            event = {}
            try:
                try:
                    event = json.loads(message)
                except ValueError as e:
                    raise BadEvent("an event must be JSON text") from e
                if not isinstance(event, dict):
                    event = {}
                    raise BadEvent("an event must be a JSON object")
                await self._receive(event)
            except BadEvent as e:
                error = {
                    "type": "invalid_request_error",
                    "message": str(e),
                    "event_id": event.get("event_id"),
                }
                await self.send("error", error=error)

    async def _receive(self, event: dict) -> None:
        match event.get("type"):
            case "session.update":
                session = event.get("session")
                await self._set_goal(
                    _text(session.get("instructions") if isinstance(session, dict) else None)
                )
            case "input_image_buffer.append":
                await self._add_frame(event.get("image"))
            case "conversation.item.create":
                await self._add_item(event.get("item"))
            case other:
                raise BadEvent(f"unsupported event type: {str(other)[:80]}")

    async def _set_goal(self, goal: str) -> None:
        await self.saved.add("goal", {"text": goal})
        if self.context is None:
            self.context = Context(goal, self.max_frames, self.keep_frames)
        else:
            self.context.change_goal(goal)
        await self.send("session.updated", session={"id": self.id, "model": self.model, "instructions": goal})

    async def _add_frame(self, image) -> None:
        if self.context is None:
            raise BadEvent("send session.update with instructions before the first image")
        if not isinstance(image, str) or not image.startswith(
            ("data:image/jpeg;base64,", "data:image/png;base64,")
        ):
            raise BadEvent("image must be a JPEG or PNG data URL")
        if len(image) > MAX_IMAGE_CHARS:
            raise BadEvent("image is too large")
        if self._unconfirmed:  # the client went on without a result, so it does not know either
            await self._finish_call(UNKNOWN)
        if self._call is None:  # a frame taken before an action's result is already out of date
            self._frame = image
            self._frame_ready.set()

    async def _add_item(self, item) -> None:
        if not isinstance(item, dict) or item.get("type") != "function_call_output":
            raise BadEvent("item must be a function_call_output")
        if self._call is None or item.get("call_id") != self._call[0]:
            raise BadEvent("no action with this call_id is waiting for a result")
        await self._finish_call(_text(item.get("output")))

    async def _finish_call(self, output: str) -> None:
        call_id, action = self._call
        await self.saved.add("result", {"call_id": call_id, "output": output})
        self.context.tell(_result(action, output))
        if self._overdone(action):
            self.context.tell("You have done that many times lately. Try something different.")
        if action.name == "click" and output != "ok":
            self._missed.append(action)
        self._acted |= output == "ok"
        self._call, self._unconfirmed = None, False
        self._call_done.set()

    # Deciding

    async def _decide_forever(self) -> None:
        failing = False
        while True:
            await self._frame_ready.wait()
            await self._trim_if_needed()
            image, self._frame = self._frame, None
            self._frame_ready.clear()
            if image != self._screen:
                self._screen = image
                self._missed.clear()
            context = self.context
            context.add_frame(image)
            goal = context.goal
            try:
                answer = await self.engine.complete(
                    context.messages(), 120, self._allowed(), self.customer, self.id
                )
                self.used += answer.used
                action = actions.parse(answer)
            except (EngineError, ValueError) as e:
                log.warning("session %s: no decision: %s", self.id, e)
                context.drop_unanswered()
                if not failing:  # said once, however long a model server takes to come back
                    message = f"{e}. The session is kept and goes on by itself once the model answers"
                    await self.send(
                        "error", error={"type": "server_error", "message": message, "event_id": None}
                    )
                failing = True
                await asyncio.sleep(1)
                continue
            failing = False
            if context.goal != goal:  # decided for a task that has just changed, so look again
                context.drop_unanswered()
                self._frame = self._frame or image
                self._frame_ready.set()
                continue
            context.add_answer(answer.strip())
            self._start_note_if_due()
            if action.name == "wait":
                await self.send("response.done", response={"status": "completed", "output": []})
            else:
                await self._act(action)

    async def _act(self, action: actions.Action) -> None:
        """Saves the action, sends it, and waits for its result, however long a person takes to approve it."""
        self._latest.append(action)
        call_id = f"call_{uuid.uuid4().hex}"
        data = {"call_id": call_id, "name": action.name, "arguments": action.arguments}
        await self.saved.add("action", data)
        self._call_done.clear()
        self._call = (call_id, action)
        self._frame = None
        self._frame_ready.clear()
        await self.send(
            "response.function_call_arguments.done",
            call_id=call_id,
            name=action.name,
            arguments=action.arguments_json,
        )
        await self._call_done.wait()

    def _allowed(self) -> str:
        overdone = [a for a in self._latest if self._overdone(a)]
        missed = [a for a in self._missed if sum(a.is_like(b) for b in self._missed) >= MISSES]
        spots = {(a.arguments["x"], a.arguments["y"]) for a in overdone + missed if a.name == "click"}
        without = {a.name for a in overdone if a.name != "click"}
        if not self._acted:
            without.add("done")
        return actions.pattern(sorted(spots), without)

    def _overdone(self, action: actions.Action) -> bool:
        return sum(action.is_like(a) for a in self._latest) >= SAME.get(action.name, LATEST + 1)

    # Trimming

    def _start_note_if_due(self) -> None:
        if self._note is None and self.context.should_trim:
            self._note = asyncio.create_task(self._write_note(self.context.note_messages()))

    async def _write_note(self, messages: list[dict]) -> str:
        try:
            note = await self.engine.complete(messages, 80, actions.NOTE, self.customer, self.id)
            self.used += note.used
            return " ".join(note.split())
        except EngineError as e:
            log.warning("session %s: no note: %s", self.id, e)
            return ""  # the actions and their results are kept either way

    async def _trim_if_needed(self) -> None:
        """Trims once the note is ready. The session only waits for the note when the context is full."""
        if self._note and (self._note.done() or self.context.is_full):
            note = await self._note
            self._note = None
            if self.context.trim(note):
                await self.saved.add("note", {"text": note})


def _result(action: actions.Action, output: str) -> str:
    return f"Result of your action {action.name} {action.arguments_json}: {output}"


def _text(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BadEvent("text must be a non-empty string")
    if len(value) > MAX_TEXT_CHARS:
        raise BadEvent(f"text is longer than {MAX_TEXT_CHARS} characters")
    return value.strip()
