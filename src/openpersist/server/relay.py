"""Stands beside an agent whose openpersist runs on another computer: `openpersist up --at wss://live.example.com`.

Agents made for OpenAI's Realtime API stop for good when their connection breaks. The one they have to this never
leaves the computer, so it stays. The one from here to the server may break: this picks the session up again, sends
what had not arrived, and finishes what the agent was waiting for. The agent only notices that an answer takes longer.
"""

import asyncio
import json
import logging
import random
import time
import uuid
import zlib
from collections.abc import Collection
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, urlencode, urlsplit

import httpx
from websockets.asyncio.client import connect as open_socket
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed, InvalidMessage, InvalidStatus
from websockets.extensions.permessage_deflate import ClientPerMessageDeflateFactory

from openpersist.client.line import LEAD, Pulse
from openpersist.client.line import MOST as MOST_SOUND
from openpersist.client.session import (
    AGAIN_TIMEOUT,
    FIRST_PAUSE,
    KEEP_TRYING,
    LOCAL,
    OPEN_TIMEOUT,
    SELDOM,
    SOON,
    proxy,
    worth_retrying,
)
from openpersist.server import older
from openpersist.server.app import PROTOCOL, _key, asks_for_older_names, respond
from openpersist.server.conversation import MAX_IMAGE_CHARS, _bare_picture

log = logging.getLogger(__name__)

# Packs base64 as small as the usual way does, in less than half the time: nothing in a picture repeats.
PACKED = ClientPerMessageDeflateFactory(compress_settings={"strategy": zlib.Z_HUFFMAN_ONLY})
TOO_LATE = "not carried out: the connection broke before this arrived, and the screen may have changed since"
MOST_FAILURES = 5  # of the server itself, after which it is of no use to try the same again
BROKEN = (ConnectionClosed, OSError, InvalidStatus, InvalidMessage)
ONCE = {  # what is said once about each thing that someone says out loud
    "input_audio_buffer.speech_started",
    "input_audio_buffer.speech_stopped",
    "input_audio_buffer.committed",
    "conversation.item.added",
    "conversation.item.done",
}


class AgentGone(Exception):
    """The agent closed its connection, so there is nothing left to do."""


@dataclass(eq=False)
class Sent:
    """Something from the agent, kept until the server has it for good."""

    kind: str  # settings, item, result, delete, ask, picture, shown, sound, or other, which is sent once
    event: dict
    on: object = None  # the connection that it went out on last
    ours: bool = False  # whether the agent knows nothing of it
    named: bool = False  # whether we gave it its event_id
    again: bool = False  # whether it went out more than once
    talk: str = ""  # the id of what was being said, if this is sound
    seconds: float = 0.0

    @property
    def id(self) -> str:
        return self.event.get("event_id", "")


TEXT = ("text", "text", "output_text")  # how a part of an answer, what is in it, and its events are called


@dataclass(eq=False)
class Answer:
    """One that the agent has seen begin, and not end."""

    response: dict
    ask: dict = field(default_factory=dict)  # what it was asked for with
    items: dict[int, dict] = field(default_factory=dict)  # as the agent has them, by their place
    first: int = 0  # the place of the first one that came after a break
    asked_again: bool = False
    cancelled: bool = False

    def finished(self) -> list[dict]:
        return [item for _, item in sorted(self.items.items()) if item["status"] == "completed"]

    def only_words(self) -> bool:
        return all(item["type"] == "message" for item in self.finished())


class Relay:
    """One connection of an agent."""

    def __init__(self, agent, address: str, query: dict, headers: dict, older_names: bool):
        self.agent, self.address, self.query, self.headers = agent, address, query, headers
        self.older_names = older_names
        self.server = None  # the connection to it, while there is one
        self.session: dict = {}
        self.kept: list[Sent] = []  # in the order in which the agent sent them
        self.answer: Answer | None = None
        self._names: dict[str, str] = {}  # what the server calls something now, and what the agent does
        self._hidden: set[str] = set()  # items that the agent knows nothing of
        self._items: set[str] = set()  # those that it knows
        self._calls: set[str] = set()  # calls that it was given
        self._talk = ""  # what is being said now
        self._said_again: list[str] = []  # what the server is about to hear once more
        self._told: set[tuple[str, str]] = set()  # what the agent was told about what is said
        self._owed = False  # whether the server answers what was said by itself
        self._failures = 0  # how often the server itself failed since the last answer
        self._watching = False  # whether the server asks the model again once the screen changes
        self._sending, self._changing = asyncio.Lock(), asyncio.Lock()

    async def open(self) -> None:
        """Raises what is wrong if the server can't be reached or refuses."""
        self.server = await self._connect(OPEN_TIMEOUT)

    def _connect(self, timeout: float):
        query = self.query | {"alive": 1} | ({"session": self.session["id"]} if self.session else {})
        return open_socket(
            f"{self.address}/v1/realtime?{urlencode(query)}",
            additional_headers=self.headers,
            proxy=proxy(self.address),
            max_size=None,
            compression=None,
            extensions=[PACKED],
            open_timeout=timeout,
            ping_interval=5,
            ping_timeout=10,
        )

    async def run(self) -> None:
        tasks = [asyncio.create_task(self._listen()), asyncio.create_task(self._stay_connected())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except AgentGone:
            pass
        except ConnectionClosed as e:  # the server said why
            code, reason = (e.rcvd.code, e.rcvd.reason) if e.rcvd else (1011, "")
            await self.agent.close(
                code if code < 1015 and code not in (1005, 1006) or code >= 3000 else 1011, reason
            )
        except (OSError, InvalidStatus, InvalidMessage) as e:
            log.warning("the session could not be picked up again: %s", e)
            await self.agent.close(1011, "the server could not be reached again")
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if self.server:
                await self.server.close()

    # From the agent to the server

    async def _listen(self) -> None:
        try:
            async for message in self.agent:
                try:
                    event = _bare_picture(message) or json.loads(message)
                except ValueError:
                    event = None
                if not isinstance(event, dict):  # the server knows what to say to that
                    if self.server:
                        await self._try(self.server, message)
                    continue
                async with self._changing:
                    await self._take(event)
                await self._send_new()
        except ConnectionClosed:
            pass

    async def _take(self, event: dict) -> None:
        type, item = event.get("type"), event.get("item")
        match type:
            case "session.update":
                self._keep("settings", event)
            case "conversation.item.create" if isinstance(item, dict):
                event["item"] = item = {"id": _id("item")} | item
                result = item.get("type") == "function_call_output"
                self._keep("result" if result else "item", event)
            case "conversation.item.delete":
                self._forget(event.get("item_id"))
                self._keep("delete", event)
            case "response.create":
                self._keep("ask", event)
            case "response.cancel":
                await self._cancel(event)
            case "input_image_buffer.append":
                for old in [s for s in self.kept if s.kind in ("picture", "shown")]:
                    self.kept.remove(old)
                    if not old.on and "event_id" in old.event:  # some agents wait for it before the next one
                        await self._tell("input_image_buffer.appended", client_event_id=old.id)
                self.kept.append(Sent("picture", event))
            case "input_audio_buffer.append" | "input_audio_buffer.commit" if isinstance(
                event.get("audio", ""), str
            ):
                rate = self._ear().get("format", {}).get("rate", 24_000)
                seconds = len(event.get("audio", "")) * 3 / 4 / 2 / rate
                self.kept.append(Sent("sound", event, talk=self._talk, seconds=seconds))
                self._drop_old_sound()
            case "input_audio_buffer.clear":
                self.kept = [s for s in self.kept if s.kind != "sound" or s.talk not in ("", self._talk)]
                self.kept.append(Sent("other", event))
            case _:
                self.kept.append(Sent("other", event))

    def _keep(self, kind: str, event: dict, ours: bool = False) -> None:
        named = "event_id" not in event
        if named:
            event["event_id"] = _id("event")
        self.kept.append(Sent(kind, event, named=named, ours=ours))

    def _forget(self, id) -> None:
        """The agent deletes an item. What stands for it on the server goes too."""
        for shown in [s for s in self.kept if s.kind == "shown" and s.talk == id]:
            self.kept.remove(shown)
        for now, known in self._names.items():
            if known == id and now in self._hidden:
                self._keep("delete", {"type": "conversation.item.delete", "item_id": now}, ours=True)

    async def _cancel(self, event: dict) -> None:
        asks = [s for s in self.kept if s.kind == "ask"]
        if self.server:
            if self.answer:
                self.answer.cancelled = True
            else:  # nobody waits for these after a break
                for ask in asks:
                    ask.kind = "other"
                self.kept = [s for s in self.kept if s not in asks or not s.on]
            return self.kept.append(Sent("other", event))
        for ask in asks:
            self.kept.remove(ask)
        self._owed = self._watching = False
        if not self.answer and asks:
            await self._begin(asks[-1].event)
        if self.answer:
            await self._end("cancelled", {"type": "cancelled", "reason": "client_cancelled"})

    def _ear(self) -> dict:
        return self.session.get("audio", {}).get("input", {})

    def _drop_old_sound(self) -> None:
        """What was silence is not needed again, except for the beginning of a word that is not noticed yet."""
        away = (
            self.session and not self.server
        )  # perhaps for hours, and somebody was in the middle of a sentence
        if not away and (self._talk or self.session and not self._ear().get("turn_detection")):
            return
        quiet = [s for s in self.kept if s.kind == "sound" and (away or not s.talk)]
        left = sum(s.seconds for s in quiet)
        for s in quiet:
            if left <= (MOST_SOUND if away or not s.on else LEAD):
                break
            left -= s.seconds
            self.kept.remove(s)

    async def _send_new(self) -> None:
        async with self._sending:
            while server := self.server:
                new = next((s for s in self.kept if s.on is not server), None)
                if new is None:
                    return
                new.again, new.on = new.again or new.on is not None, server
                if not await self._try(server, json.dumps(self._as_the_server_knows(new.event))):
                    return
                if new.kind == "other" and new in self.kept:
                    self.kept.remove(new)

    def _as_the_server_knows(self, event: dict) -> dict:
        for name in ("item_id", "response_id", "previous_item_id"):
            now = [
                n for n, known in self._names.items() if known == event.get(name) and n not in self._hidden
            ]
            if now:
                event = event | {name: now[-1]}
        return event

    async def _try(self, server, message) -> bool:
        try:
            await server.send(message)
            return True
        except ConnectionClosed:  # `_stay_connected` sees to it
            return False

    # From the server to the agent

    async def _stay_connected(self) -> None:
        broke_at, pause, server, pulse = 0.0, FIRST_PAUSE, self.server, None
        while True:
            try:
                if server is None:
                    server = await self._connect(AGAIN_TIMEOUT)
                    await self._pick_up(server)
                    log.info("session %s: picked up again", self.session["id"])
                self.server = server
                await self._send_new()
                pulse = Pulse(server)
                async for message in server:
                    if not pulse.is_sign(message):
                        await self._pass(message)
                raise ConnectionClosed(server.protocol.close_rcvd, server.protocol.close_sent)
            except BROKEN as e:
                now = time.monotonic()
                if self.server:  # it was working until now
                    broke_at, pause = now, FIRST_PAUSE
                self.server = None
                if server:
                    await server.close()
                    server = None
                self._failures += isinstance(e, ConnectionClosed) and bool(e.rcvd) and e.rcvd.code == 1011
                if (
                    self._failures > MOST_FAILURES
                    or not self.session
                    or now >= broke_at + KEEP_TRYING
                    or not worth_retrying(e)
                ):
                    raise
                log.info("connection lost (%s); picking the session up again", type(e).__name__)
            finally:
                if pulse:
                    pulse.stop()
                if server and server is not self.server:
                    await server.close()
            await asyncio.sleep(pause * random.uniform(0.5, 1))
            pause = min(2 * pause, 2 if time.monotonic() - broke_at < SOON else SELDOM)

    async def _tell(self, type: str, **fields) -> None:
        if self.older_names:
            if (then := older.event(type, fields)) is None:
                return
            type, fields = then
        try:
            event_id = {"event_id": _id("event")}
            await self.agent.send(json.dumps({"type": type} | event_id | fields))
        except ConnectionClosed as e:
            raise AgentGone from e

    async def _pass(self, message: str) -> None:
        event = json.loads(message)
        id = event.get("item_id") or (event.get("item") or {}).get("id")
        if id in self._hidden:
            done = [s for s in self.kept if s.kind in ("delete", "result") and _about(s.event) == id]
            return self._drop(next(iter(done), None))
        if self._said_again and id not in self._names and _is_sound(event["type"]):
            self._names[id] = self._said_again.pop(0)
        began = event["type"] == "response.created"
        again = began and self.answer is not None and self.answer.asked_again
        if again:  # the agent has seen this answer begin already
            self._names[event["response"]["id"]] = self.answer.response["id"]
        for now, known in self._names.items():
            message = message.replace(now, known)
        event = json.loads(message)
        if await self._note(event) and not again:
            type = event.pop("type")
            await self._tell(type, **event)

    async def _note(self, event: dict) -> bool:
        """Keeps up with what the agent knows. Returns whether it is to be told of this."""
        type, answer = event["type"], self.answer
        item = event.get("item") or {}
        id = event.get("item_id") or item.get("id")
        if type in ONCE and (self._is_said(id) or type.startswith("input_audio")):
            if (type, id) in self._told:
                return False
            self._told.add((type, id))
        if "output_index" in event and answer:
            event["output_index"] += answer.first
        match type:
            case "session.created":
                self.session = event["session"]
            case "session.updated":
                self.session = event["session"]
                self._drop(next((s for s in self.kept if s.kind == "settings" and s.on), None))
            case "conversation.item.added":
                self._items.add(id)
            case "conversation.item.done":
                self._items.add(id)
                self._has_arrived(id)
            case "conversation.item.deleted":
                sent = next((s for s in self.kept if s.kind == "delete" and _about(s.event) == id), None)
                self._drop(sent)
                return not (sent and sent.ours)
            case "input_image_buffer.appended":
                for s in self.kept:
                    if s.kind == "picture" and s.id == event["client_event_id"]:
                        del s.event["event_id"]
            case "input_audio_buffer.speech_started":
                self._talk = id
                self._is_talk(id)
            case "input_audio_buffer.committed":
                self._is_talk(id)
                self._talk = ""
                self._owed = bool((self._ear().get("turn_detection") or {}).get("create_response"))
            case (
                "conversation.item.input_audio_transcription.completed"
                | "conversation.item.input_audio_transcription.failed"
            ):
                self._is_written_down(id)
            case "response.created" if not (answer and answer.asked_again):
                asks = [s for s in self.kept if s.kind == "ask" and s.on]
                self.kept = [s for s in self.kept if s not in asks]
                self.answer = Answer(event["response"], asks[-1].event if asks else {})
                self._owed = self._watching = False
            case "response.created":
                self._drop(next((s for s in self.kept if s.kind == "ask" and s.ours), None))
                answer.asked_again = False
            case "response.output_item.added" if answer:
                answer.items[event["output_index"]] = item | {"status": "in_progress", "so_far": ""}
            case "response.output_text.delta" | "response.output_audio_transcript.delta" if (
                answer and event["output_index"] in answer.items
            ):
                answer.items[event["output_index"]]["so_far"] += event["delta"]
            case "response.function_call_arguments.done":
                self._calls.add(event["call_id"])
                if answer:  # the agent may already be carrying it out
                    answer.items[event["output_index"]] |= {
                        "arguments": event["arguments"],
                        "status": "completed",
                    }
            case "response.output_item.done" if answer:
                answer.items[event["output_index"]] = item
            case "response.done" if answer:
                response = event["response"]
                shown = any(s.kind in ("picture", "shown") for s in self.kept)
                self._watching = shown and response["status"] == "completed" and not response["output"]
                self.answer, self._failures = None, 0
                if response["status"] == "completed":
                    for talk in {s.talk for s in self.kept if s.kind == "sound"} - {"", self._talk}:
                        self._is_written_down(talk)
            case "error":
                return await self._refused(event["error"])
        return True

    async def _refused(self, error: dict) -> bool:
        sent = next((s for s in self.kept if s.id and s.id == error.get("event_id")), None)
        if not sent:
            return True
        self._drop(sent)
        if sent.kind == "delete" and sent.again and not sent.ours:  # it was gone already
            await self._tell("conversation.item.deleted", item_id=sent.event["item_id"])
            return False
        if sent.named:
            error["event_id"] = None
        return not sent.ours

    def _drop(self, sent: Sent | None) -> None:
        if sent in self.kept:
            self.kept.remove(sent)

    def _has_arrived(self, id: str) -> None:
        sent = next(
            (s for s in self.kept if s.kind in ("item", "result") and s.event["item"]["id"] == id), None
        )
        if not sent:
            return
        pictures = [p for p in sent.event["item"].get("content") or () if p.get("type") == "input_image"]
        if not pictures:
            return self._drop(sent)
        # Pictures are never saved, so the newest one is sent once more after a break.
        after = self.kept[self.kept.index(sent) :]
        self.kept = [s for s in self.kept if s.kind not in ("picture", "shown") or s in after]
        sent.kind, sent.talk = "shown", id
        sent.event = {
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user", "content": pictures[-1:]},
        }

    # What is said out loud. The server keeps it in words, and so it is lost if the line breaks before it has them.

    def _is_said(self, id: str) -> bool:
        return any(s.kind == "sound" and s.talk == id for s in self.kept)

    def _is_talk(self, id: str) -> None:
        for s in self.kept:
            if s.kind == "sound" and not s.talk and s.on:
                s.talk = id

    def _is_written_down(self, id: str) -> None:
        self.kept = [s for s in self.kept if s.kind != "sound" or s.talk != id]
        self._told = {(type, said) for type, said in self._told if said != id}

    # After a break

    async def _pick_up(self, server) -> None:
        """Brings the agent and the server to the same point again. What the agent sent and the server doesn't have
        follows, in its order."""
        session = json.loads(await server.recv())["session"]
        async with self._changing:
            await self._bring_together(server, session)

    async def _bring_together(self, server, session: dict) -> None:
        self.session = session
        waiting = {call["call_id"]: call for call in session["unconfirmed_calls"]}
        for sent in [s for s in self.kept if s.kind == "result" and s.on and not s.ours]:
            if sent.event["item"].get("call_id") not in waiting:  # it had arrived
                self._drop(sent)
                for done in ("conversation.item.added", "conversation.item.done"):
                    await self._tell(done, item=sent.event["item"], previous_item_id=None)
        await self._look_up_words(server, session)
        self._hear_again()
        for sent in [s for s in self.kept if s.kind == "shown"]:
            id = _id("item")
            sent.event["item"]["id"] = id
            self._names[id] = sent.talk
            self._hidden.add(id)

        asks = [s for s in self.kept if s.kind == "ask" and not s.ours]
        self.kept = [s for s in self.kept if not (s.kind == "ask" and s.ours)]
        lost = [id for id in waiting if id not in self._calls]
        self.kept = [self._call_off(id) for id in lost] + self.kept
        self._owed = self._owed or bool(lost)
        answer = self.answer
        if answer and answer.cancelled:
            await self._end("cancelled", {"type": "cancelled", "reason": "client_cancelled"})
        elif answer and answer.finished() and not (lost and answer.only_words()):  # only its end is missing
            await self._end("completed")
        elif (answer or asks or self._owed) and (text := await self._missed(server, session)):
            await self._begin(self._first_sent(asks))
            await self._say(text)
            await self._end("completed")
        elif answer and (asks or self._said_again):  # another answer comes in its place
            await self._end("cancelled", {"type": "cancelled", "reason": "turn_detected"})
        elif answer:
            await self._break_off()
            answer.first = len(answer.items)
            answer.asked_again = True
            self._keep("ask", {k: v for k, v in answer.ask.items() if k != "event_id"} or _ask(), ours=True)
        elif (self._owed and not self._said_again or self._watching) and not asks:
            self._keep("ask", _ask(), ours=True)
        self._show_before_asking()

    def _show_before_asking(self) -> None:
        """What was asked before the break is answered with the screen as it is now, which may have come later."""
        first = next((s for s in self.kept if s.kind == "ask"), None)
        if first:
            after = self.kept[self.kept.index(first) :]
            for picture in [s for s in after if s.kind in ("picture", "shown")]:
                self.kept.remove(picture)
                self.kept.insert(self.kept.index(first), picture)

    def _call_off(self, call_id: str) -> Sent:
        """A call that never got here was decided on a screen from before the break. The model has to look again."""
        self._calls.add(call_id)
        item = {"id": _id("item"), "type": "function_call_output", "call_id": call_id, "output": TOO_LATE}
        self._hidden.add(item["id"])
        event = {"type": "conversation.item.create", "event_id": _id("event"), "item": item}
        return Sent("result", event, ours=True)

    def _first_sent(self, asks: list[Sent]) -> dict:
        """What the server has answered already doesn't have to be asked again."""
        sent = [s for s in asks if s.on]
        if self.answer or not sent:
            return {}
        self.kept = [s for s in self.kept if s not in sent]
        return sent[-1].event

    async def _look_up_words(self, server, session: dict) -> None:
        """The server may have written a recording down, or answered it, while nobody had noticed the break yet."""
        now = {known: name for name, known in self._names.items()}
        for talk in {s.talk: None for s in self.kept if s.kind == "sound" and s.talk}:
            item = await self._look_up(server, now.get(talk, talk))
            if not item:
                continue  # it was still being said
            words = " ".join(part["transcript"] for part in item["content"] if part.get("transcript"))
            if not words:  # a model that hears answers the sound itself
                last = await self._look_up(server, session.get("last_item_id"))
                if not (last and last.get("role") == "assistant"):
                    continue
            if talk == self._talk:
                self._talk = ""
                self._owed = bool((self._ear().get("turn_detection") or {}).get("create_response"))
                await self._tell("input_audio_buffer.committed", item_id=talk, previous_item_id=None)
            done = ("conversation.item.input_audio_transcription.completed", talk)
            if words and self._ear().get("transcription") and done not in self._told:
                await self._tell(done[0], item_id=talk, content_index=0, transcript=words)
            self._is_written_down(talk)

    def _hear_again(self) -> None:
        """Without its words, what the server has of a recording is no use, so the recording takes its place."""
        self._said_again = list(dict.fromkeys(s.talk for s in self.kept if s.kind == "sound" and s.talk))
        now = {known: name for name, known in self._names.items()}
        for talk in self._said_again:
            self._names.pop(now.get(talk), None)
            event = {
                "type": "conversation.item.delete",
                "item_id": now.get(talk, talk),
                "event_id": _id("event"),
            }
            first = next(i for i, s in enumerate(self.kept) if s.kind == "sound" and s.talk == talk)
            self.kept.insert(first, Sent("delete", event, ours=True))

    async def _missed(self, server, session: dict) -> dict | None:
        """The answer in words that was complete before the line broke, or while nobody had noticed that yet."""
        last = session.get("last_item_id")
        if not last or last in self._items:
            return None
        item = await self._look_up(server, last)
        return item if item and item.get("role") == "assistant" and item.get("content") else None

    async def _look_up(self, server, id: str | None) -> dict | None:
        """An item as the server has it, if it does."""
        if not id:
            return None
        await server.send(json.dumps({"type": "conversation.item.retrieve", "item_id": id}))
        async for message in server:
            event = json.loads(message)
            if event["type"] == "error":
                return None
            if event["type"] == "conversation.item.retrieved":
                return event["item"]
        raise ConnectionClosed(None, None)

    # Events that the agent waits for and that the line swallowed, as the server would have sent them

    async def _begin(self, ask: dict) -> None:
        self._owed = self._watching = False
        if self.answer:
            return
        options = ask.get("response") or {}
        response = {
            "id": _id("resp"),
            "object": "realtime.response",
            "status": "in_progress",
            "status_details": None,
            "output": [],
            "output_modalities": self.session.get("output_modalities", ["text"]),
            "max_output_tokens": self.session.get("max_output_tokens", "inf"),
            "metadata": options.get("metadata"),
            "usage": None,
        }
        self.answer = Answer(response, ask)
        await self._tell("response.created", response=response)

    async def _break_off(self) -> None:
        """Ends what was being written, as when a call is dropped."""
        for place, item in self.answer.items.items():
            if "so_far" not in item:
                continue
            if item["status"] == "in_progress":
                item["status"] = "incomplete"
            shown = {k: v for k, v in item.items() if k != "so_far"}
            self.answer.items[place] = shown
            await self._tell("response.output_item.done", **self._at(place), item=shown)
            if shown["status"] == "completed":
                await self._tell("conversation.item.done", item=shown, previous_item_id=None)

    async def _end(self, status: str, details: dict | None = None) -> None:
        await self._break_off()
        answer, self.answer = self.answer, None
        output = answer.finished()
        response = answer.response | {"status": status, "status_details": details, "output": output}
        await self._tell("response.done", response=response)

    def _at(self, place: int) -> dict:
        return {"response_id": self.answer.response["id"], "output_index": place}

    async def _say(self, item: dict) -> None:
        text = "".join(part.get("text") or part.get("transcript") or "" for part in item["content"])
        place = next((p for p, i in self.answer.items.items() if i["id"] == item["id"]), None)
        so_far = self.answer.items[place].get("so_far", "") if place is not None else ""
        if place is None:
            place = len(self.answer.items)
            begun = item | {"status": "in_progress", "content": []}
            await self._tell("response.output_item.added", **self._at(place), item=begun)
        self.answer.items[place] = item | {"status": "completed"}
        self._items.add(item["id"])
        at = self._at(place) | {"item_id": item["id"], "content_index": 0}
        aloud = any(part["type"] == "output_audio" for part in item["content"])  # the sound of it is lost
        kind, name, called = ("audio", "transcript", "output_audio_transcript") if aloud else TEXT
        if not so_far:
            await self._tell("response.content_part.added", **at, part={"type": kind, name: ""})
        await self._tell(f"response.{called}.delta", **at, delta=text.removeprefix(so_far))
        await self._tell(f"response.{called}.done", **at, **{name: text})
        await self._tell("response.content_part.done", **at, part={"type": kind, name: text})
        await self._tell("response.output_item.done", **self._at(place), item=self.answer.items[place])
        for done in ("conversation.item.added", "conversation.item.done"):
            await self._tell(done, item=self.answer.items[place], previous_item_id=None)


def _id(kind: str) -> str:
    return f"{kind}_{uuid.uuid4().hex[:20]}"


def _ask() -> dict:
    return {"type": "response.create"}


def _about(event: dict) -> str | None:
    """The id of the item that an event is about."""
    return event.get("item_id") or (event.get("item") or {}).get("id")


def _is_sound(type: str) -> bool:
    return type.startswith("input_audio_buffer.") or type.endswith("input_audio_transcription.delta")


# The address that agents connect to


@asynccontextmanager
async def relaying(address: str, port: int, key: str = "", origins: Collection[str] = ()):
    """Everything is as if the server at `address` were at this port."""

    async def check(connection, request):
        url = urlsplit(request.path)
        if url.path == "/health":
            return connection.respond(200, "ok\n")
        # Any web page could otherwise use the key that is only known here.
        origin = request.headers.get("Origin")
        if origin and origin not in origins:
            return connection.respond(403, "this web page may not connect; docs/web.md says how it can\n")
        given = key or _key(request)
        headers = {"Authorization": f"Bearer {given}"} if given else {}
        if url.path == "/v1/models":
            return await _models(connection, address, headers)
        if url.path != "/v1/realtime":
            return connection.respond(404, "not found\n")
        query = dict(parse_qsl(url.query))
        relay = Relay(connection, address, query, headers, asks_for_older_names(request))
        try:
            await relay.open()
        except InvalidStatus as e:
            return connection.respond(e.response.status_code, (e.response.body or b"").decode())
        except (OSError, InvalidMessage) as e:
            log.warning("%s can't be reached: %s", address, e)
            return connection.respond(502, f"{address} can't be reached\n")
        connection.relay = relay

    async def handle(connection):
        await connection.relay.run()

    async with serve(
        handle,
        LOCAL[1],
        port,
        process_request=check,
        select_subprotocol=lambda _, offered: PROTOCOL if PROTOCOL in offered else None,
        max_size=MAX_IMAGE_CHARS + 10_000,
        compression=None,  # the agent is on this computer
        open_timeout=2 * OPEN_TIMEOUT,
    ) as server:
        yield server


async def _models(connection, address: str, headers: dict):
    try:
        async with httpx.AsyncClient(trust_env=proxy(address) is True, timeout=30) as client:
            answer = await client.get(f"{address.replace('ws', 'http', 1)}/v1/models", headers=headers)
    except httpx.HTTPError:
        return connection.respond(502, f"{address} can't be reached\n")
    return respond(
        connection, answer.status_code, answer.text, answer.headers.get("Content-Type", "text/plain")
    )
