"""The one place that knows which model server is in use, and what a model needs from it.

vLLM is for NVIDIA cards with several sessions at once, llama.cpp for one person's own computer. Ollama and LM Studio
are programs that many people have already.

Everything outside this file speaks OpenAI's chat format. A server that speaks another one has `written` and `read`,
which translate at the door.
"""

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing, suppress
from dataclasses import dataclass
from itertools import accumulate
from typing import ClassVar
from urllib.parse import urlsplit

import httpx

from openpersist.server.bare import BareCall
from openpersist.server.early import Early
from openpersist.server.form import MARK, NUMBER, Forms, form, kinds, value

log = logging.getLogger(__name__)

WAKING = 300  # seconds that a GPU that stopped may take until it answers
LOADING = 600  # seconds that a large model may take to be loaded from a slow disk
SILENCE = 10  # seconds that a model server may say nothing while it answers, before it is asked again
# Kept open between answers, because a new connection to a server far away costs several trips there and back.
KEPT_OPEN = 300  # seconds
# How llama.cpp, vLLM and OpenAI's format say that a prompt has too many tokens.
TOO_MUCH = r"exceed_context_size|exceeds the available context|context_length_exceeded|maximum (context|model|input) length"
ENOUGH = 12_288  # tokens; with less room than this, a session forgets early
CONTEXT = (
    14_336  # tokens; room for the prompt that the service builds with 6 frames, and for writing down speech
)
# Tokens in one answer with text and tool calls. With 512, three of five forms that OpenDive filled in with Holo4 35B ended in
# the middle of a call with many steps. A model that repeats itself without end is stopped here too, only later.
MAX_REPLY = 1_536
WAIT = "keep_watching"  # what a model calls to do nothing yet
WAIT_ENDS = 0.5  # seconds that it may go on writing after that, which is enough to end by itself
MAX_VALUE = 512  # tokens in one text of a call that is filled in
MAY_THINK = 4_096  # tokens for the thought of a model that the app asks to think
A_THOUGHT = 1_000  # tokens that a model may think which can't be kept from it
# How a chat template, or a server in front of one, says that it doesn't know a way to ask for less thinking.
NOT_THAT_WAY = r"\breasoning\b|reasoning.?effort|enable_thinking|thinking_mode|not support think|think value"
# Google's own words for Gemma 4, and before the recording, not after it. Gemma 4 12B wrote down 22 of 23 recordings
# right this way. With other words after the recording, it often answered that it can't hear.
WRITE_DOWN = """Transcribe the following speech segment in its original language. Follow these specific instructions for formatting the answer:
* Only output the transcription, with no newlines."""


class EngineError(Exception):
    pass


@dataclass(frozen=True)
class Usage:
    """Tokens that one answer took. `cached` is the part of `input` that the model server still knew."""

    input: int = 0
    cached: int = 0
    output: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.input + other.input, self.cached + other.cached, self.output + other.output)


@dataclass(frozen=True)
class Piece:
    """More of a call that is still being written. Nothing about it is checked."""

    call: int  # which one of the answer's calls
    name: str
    arguments: str  # only what is new


class Media(dict):
    """A part of a prompt. A picture goes to the model server again with each answer that still sees it, but is written as
    JSON only once: for six screens, that took longer than all else that happens here to a step."""

    _written: tuple[str, bytes] | None = None

    def written(self) -> bytes:
        url = self["image_url"]["url"]
        if self._written is None or self._written[0] is not url:
            self._written = url, json.dumps(self).encode()
        return self._written[1]


def as_json(body: dict) -> bytes:
    pictures: list[bytes] = []
    mark = uuid.uuid4().hex  # which nobody can have said

    def without(value):
        if isinstance(value, Media) and value.get("type") == "image_url":
            pictures.append(value.written())
            return mark
        if isinstance(value, dict):
            return {name: without(one) for name, one in value.items()}
        return [without(one) for one in value] if isinstance(value, list | tuple) else value

    text = json.dumps(without(body), separators=(",", ":")).encode().split(f'"{mark}"'.encode())
    return b"".join(part for pair in zip(text, [*pictures, b""], strict=True) for part in pair)


JSON = {"Content-Type": "application/json"}


class Reply(str):
    """The model's text, and what it took."""

    used = Usage()


class TooMuch(EngineError):
    """The prompt is longer than the model takes."""


class TooLong(EngineError):
    """The answer reached the most tokens it may take. What came before this is the start of it."""


class Unavailable(EngineError):
    """The model server is away or too busy, so the same request may work a little later."""


class Starting(Unavailable):
    """The model server says that the model isn't there yet."""


class AskAgain(Unavailable):
    """The model did not take what it was sent, and from now on it is asked in another way."""


class InTurns(AskAgain):
    """The model takes only a conversation in turns, and from now on it is given one."""


class Thoughts:
    """Takes the model's thoughts out of its text while that is still being written.

    Most servers do that themselves, but vLLM only if it was told how the model marks them. And Gemma 4 opens an empty
    thought before it answers. Its chat template writes that for it at the start of a turn, but not right after a
    tool's result, so there the model writes it itself, in the middle of its answer.
    """

    MARKERS: ClassVar[dict[str, str]] = {
        "<|channel>": "<channel|>",
        "<think>": "</think>",
        "[THINK]": "[/THINK]",
    }

    def __init__(self):
        self._held, self._end, self._begun = "", "", False  # `_end` is what ends the thought that we are in
        self._thought = ""
        self.followed = False  # whether more text came after one that was passed on
        self.leaked = (
            False  # whether one was passed on, because its start was in the prompt and only its end came
        )

    @property
    def any(self) -> bool:
        """Whether the model really thought. Gemma's empty thought has only a title."""
        return self.leaked or bool(self._thought.strip().removeprefix("thought").strip())

    def without(self, text: str) -> str:
        """What of the text so far can be passed on. The start of a marker is held back until it is clear."""
        self._held += text
        kept = ""
        while True:
            markers = [self._end] if self._end else [*self.MARKERS, *self.MARKERS.values()]
            found = [marker for marker in markers if marker in self._held]
            if not found:
                break
            marker = min(found, key=self._held.index)
            before, _, self._held = self._held.partition(marker)
            kept += self._sorted(before)
            self.leaked = self.leaked or bool(
                not self._end and marker not in self.MARKERS and (self._begun or kept.strip())
            )
            self._end = "" if self._end else self.MARKERS.get(marker, "")
        start = max(
            (n for marker in markers for n in range(1, len(marker)) if self._held.endswith(marker[:n])),
            default=0,
        )
        end = len(self._held) - start
        kept += self._sorted(self._held[:end])
        self._held = self._held[end:]
        return self._first(kept)

    def rest(self) -> str:
        """What was held back, once no more text comes."""
        held, self._held = self._held, ""
        return self._first(self._sorted(held))

    def _sorted(self, text: str) -> str:
        if self._end:
            self._thought += text
        elif self.leaked and text.strip():
            self.followed = True
        return "" if self._end else text

    def _first(self, text: str) -> str:
        """An answer doesn't begin with the empty line after a thought."""
        text = text if self._begun else text.lstrip()
        self._begun = self._begun or bool(text)
        return text


def http_to(url: str, key: str = "", **options) -> httpx.AsyncClient:
    """For requests to a model server. Its key does not go over a connection that others can read."""
    if key and url.startswith("http://") and not is_here(url):
        raise ValueError("a key must not be sent over an open connection; use an https:// address")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    # A proxy from the environment, as many companies have, can't reach this computer.
    return httpx.AsyncClient(base_url=url, headers=headers, trust_env=not is_here(url), **options)


def is_here(url: str) -> bool:
    """Whether an address is on this computer."""
    return urlsplit(url).hostname in ("localhost", "127.0.0.1", "::1")


class ModelServer:
    """What all of them share: OpenAI's chat format over HTTP."""

    path = "/v1/chat/completions"
    separates_customers = False  # whether one customer's cache is kept away from another's
    calls_tools = True  # whether `stream` can be given tools
    takes_effort = True  # whether an app can say how much the model thinks
    strict_tools = True  # whether to ask that calls are held to the tool's schema
    hears = False  # whether the model takes audio
    silence = SILENCE  # seconds; more for a model on a slow computer
    ears: "ModelServer | None" = None  # writes speech down in place of the model itself
    voice = None  # says the answers aloud; see voice.py
    follow = None  # writes speech down while it is being spoken, if it can; see words.py
    context: int | None = None  # tokens that a prompt and its answer can take, if we know
    ahead = False  # whether it is given frames to read before anyone asks for an answer; see ahead.py
    reflexes = (
        False  # whether what it said is so is remembered for when the same picture comes back; see reflex.py
    )
    keeps_prompts = False  # whether it can do that, and it costs nobody money
    fewest = 1  # tokens that an answer must at least be allowed to have
    thoughts = 0  # tokens that it may think, on top of an answer; some models can't be kept from it
    # How to ask for as little thinking as possible, tried in this order until the model answers without a thought.
    ways: ClassVar[tuple[dict, ...]] = ({},)
    shows_thoughts = False  # whether its server passes them on as if they were the answer
    always_thinks = False  # whether none of them helped, so that it gets `thoughts` for it
    leaks = False  # whether it wrote a thought into its answer when it was asked not to think
    one_call = False  # whether it may write only one call in each answer, because it didn't stop after one
    start_with = ""  # the options that its server has to be started with, if we know them
    in_turns = False  # whether the user and the model have to take turns, which is noticed by itself
    sleeps = False  # whether its GPU stops while nobody uses it, so that it has to be woken
    _waking: asyncio.Task | None = None
    early: Early | None = None  # sends pictures and sound ahead of the request, to a server that keeps them
    company = ""  # who else gets what is sent to this server; empty if it is ours
    marks_data = "data:"  # what each line of a streamed answer begins with
    settings: ClassVar[
        dict[str, type]
    ] = {}  # what models.toml can say about this kind, besides what it can about all
    elsewhere = False  # whether it always is another company's, which clients must be told
    needs_url = True  # whether it is somewhere else than in this service
    kept_open: float = KEPT_OPEN  # how long a connection may rest and still be used again
    picked = True  # whether clients can ask for it, or it only serves another model
    max_sessions: int | None = None  # at once on this model; None leaves it to the service's own limit

    def __init__(self, url: str, model: str, key: str = "", session_header: str = "", timeout: float = 60):
        """`session_header` names a header that keeps a session on one of several model servers, near its cache."""
        self.model, self._session_header = model, session_header
        limits = httpx.Limits(keepalive_expiry=self.kept_open)
        self._http = http_to(url, key, timeout=timeout, limits=limits)
        self._ways, self._taken = (
            [*self.ways],
            None,
        )  # those that are left, and the last one that was not refused
        self._efforts: dict[str, list[dict]] = {}  # the same for each effort that an app asked for

    @property
    def manner(self) -> tuple:
        """How the model is asked. This changes while we find out what it needs."""
        return self._ways[0], self.thoughts, self.in_turns

    def _it_thought(self, way: dict) -> None:
        """Asks in the next way from now on, after the model thought although it was asked like this not to."""
        if self.thoughts or way is not self._ways[0]:  # it may, or another session noticed it first
            return
        if len(self._ways) > 1:
            self._taken = self._ways.pop(0)
        else:
            self.always_thinks, self.thoughts = True, A_THOUGHT
            log.info("%s: always thinks before it answers", self.model)

    def _to_think(self, effort: str) -> list[dict]:
        """The ways to ask for a thought, tried in this order until the server takes one."""
        return [{"reasoning_effort": effort}, {"reasoning": {"effort": effort}}]

    def _thinking(self, body: dict, way: dict) -> dict:
        """The request in one of those ways, in place of the one that asks for as little as possible."""
        return {name: value for name, value in body.items() if name not in self._ways[0]} | way

    def _way(self, effort: str | None) -> dict:
        if effort in (None, "none"):
            return self._ways[0]
        ways = self._efforts.setdefault(effort, self._to_think(effort))
        return ways[0] if ways else self._ways[0]  # it can't be told, and answers as it does without

    def _refused(self, way: dict) -> bool:
        """Takes the next way, after the server did not know this one. Returns whether there is another."""
        for effort, ways in self._efforts.items():
            if any(way is one for one in ways):
                if way is ways[0]:  # or another session noticed it first
                    ways.pop(0)
                    if not ways:
                        log.warning("%s: can't be asked for reasoning effort %s", self.model, effort)
                return True
        if way is not self._ways[0]:
            return True
        if not way:
            return False
        self._ways.pop(0)
        if not self._ways:
            self._ways = [self._taken or {}]
        return True

    def _options(self, customer: str) -> dict:
        """How this server is told to keep customers apart and not to think first."""
        raise NotImplementedError

    def _request(self, messages: list[dict], customer: str, session: str) -> dict:
        return {
            "model": self.model,
            "messages": _in_turns(messages) if self.in_turns else messages,
            "temperature": 0,
            **self._options(customer),
        }

    def written(self, body: dict) -> dict:
        """A whole request, as this server takes it."""
        return body

    def read(self, answer: dict) -> dict:
        """A whole answer or a part of one, as OpenAI's format has it."""
        return answer

    async def prepare(self) -> None:
        """Gets the model ready, where that takes more than asking it something."""

    def wake(self) -> None:
        """Starts a GPU that stopped, before anyone asks it something. Returns at once."""
        if self.sleeps and (self._waking is None or self._waking.done()):
            self._waking = asyncio.create_task(self._wake(), name="wake")

    async def _wake(self) -> None:
        started = time.monotonic()
        while time.monotonic() - started < WAKING:
            try:
                r = await self._http.get("/health", timeout=self.silence)
                if r.is_success:
                    log.info("%s: awake after %.1f s", self.model, time.monotonic() - started)
                    return
            except httpx.HTTPError:
                pass  # some hosts let requests wait, others refuse them until the model is there
            await asyncio.sleep(0.5)
        log.warning("%s: still not awake after %d s", self.model, WAKING)

    def _headers(self, session: str) -> dict:
        return {self._session_header: session} if self._session_header and session else {}

    def get_ready(self, part: dict, session: str, frame: bool = False) -> None:
        """Takes a picture or a recording that a request will probably need soon."""
        if self.early:
            self.early.send(part, session, frame)

    async def write_down(self, recordings: list[dict], customer: str = "", session: str = "") -> Reply:
        """What was said, in words. Takes the parts of one recording."""
        messages = [{"role": "user", "content": [{"type": "text", "text": WRITE_DOWN}, *recordings]}]
        return await self.complete(messages, 1_000, customer, session)

    async def complete(
        self,
        messages: list[dict],
        max_tokens: int,
        customer: str = "",
        session: str = "",
    ) -> Reply:
        started = time.monotonic()
        named = self.early.named(messages, session) if self.early else messages
        way = self._ways[0]
        body = self._request(named, customer, session) | {"max_tokens": max_tokens + self.thoughts}
        try:
            r = await self._http.post(
                self.path, content=as_json(self.written(body)), headers=JSON | self._headers(session)
            )
        except httpx.HTTPError as e:
            raise Unavailable(f"model server unreachable: {type(e).__name__}") from e
        if r.status_code == 409 and self.early:
            self.early.forget(session)
            return await self.complete(messages, max_tokens, customer, session)
        if r.is_error:
            raise self.refusal(r.status_code, r.text, way)
        total = time.monotonic() - started
        if (working := _worked(r)) is not None:
            log.info("whole answer: %.3f s, of it %.3f s in the model server", total, working)
        answer = self.read(r.json())
        message = answer["choices"][0]["message"]
        text = message["content"] or ""
        thoughts = Thoughts()
        text = thoughts.without(text) + thoughts.rest()
        if thoughts.any or _thought(message):
            self._it_thought(way)
        reply = Reply(text)
        reply.used = _usage(answer.get("usage"))
        return reply

    def _tools(self, tools: list[dict]) -> list[dict]:
        # `strict` makes vLLM keep the arguments to the tool's schema. llama.cpp always does, except
        # for the length of a list, which `Lists` sees to. Without any arguments,
        # it made Qwen3.5-9B write tabs until it was cut off, because the call never came to its end.
        return [
            {"type": "function", "function": tool | ({"strict": True} if self._is_strict(tool) else {})}
            for tool in tools
        ]

    def _is_strict(self, tool: dict) -> bool:
        return self.strict_tools and bool(tool["parameters"].get("properties"))

    def _with_tools(self, body: dict, tools: list[dict], must_call: bool, one_call: bool = False) -> dict:
        """The request of an answer that may call these, or has to."""
        required = {"tool_choice": "required"} if must_call else {}
        single = {"parallel_tool_calls": False} if one_call or self.one_call else {}
        return body | {"tools": self._tools(tools)} | required | single

    async def read_ahead(
        self, messages: list[dict], tools: list[dict], customer: str = "", session: str = ""
    ) -> None:
        """Has the server read the start of a prompt, which it then still knows when the whole of it comes."""
        named = self.early.named(messages, session) if self.early else messages
        way = self._ways[0]
        body = self._request(named, customer, session) | {"max_tokens": self.fewest}
        if tools:
            body["tools"] = self._tools(tools)
        try:
            r = await self._http.post(
                self.path,
                content=as_json(self.written(body)),
                headers=JSON | self._headers(session),
                timeout=self.silence,
            )
        except httpx.HTTPError as e:
            raise Unavailable(f"model server unreachable: {type(e).__name__}") from e
        if r.status_code == 409 and self.early:
            self.early.forget(session)
        if r.is_error:
            raise self.refusal(r.status_code, r.text, way)

    async def stream(
        self,
        messages: list[dict],
        tools: list[dict],
        customer: str = "",
        session: str = "",
        *,
        must_call: bool = False,
        max_tokens: int | None = None,
        one_call: bool = False,
        temperature: float | None = None,
        effort: str | None = None,
        more: dict | None = None,
    ) -> AsyncIterator[str | Piece | list[dict] | Usage]:
        """Answers in the model's own way of calling tools. With `must_call`, it can't answer in words alone, and with
        `one_call` it makes no more than one. `temperature` and `effort`, how much it thinks, are what the app asked for.
        `more` goes into the request as it is.

        Yields text and calls as they are written, then a list of the whole calls if there are any, and what it used
        if the server says.
        """
        started = time.monotonic()
        if self.early:
            messages = self.early.named(messages, session)
        way = self._way(effort)
        thinks = way is not self._ways[0]
        body = self._request(messages, customer, session)
        if thinks:
            body = self._thinking(body, way)
        if temperature is not None:
            body["temperature"] = temperature
        body |= {
            "max_tokens": (max_tokens or MAX_REPLY)
            + (max(self.thoughts, MAY_THINK) if thinks else self.thoughts),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            body = self._with_tools(body, tools, must_call, one_call)
        body |= more or {}
        calls: dict[int, dict] = {}
        lists: dict[int, Lists] = {}
        given = {tool["name"]: tool["parameters"] for tool in tools}
        full = False  # whether a call was ended because its list was full
        waits_since = None  # when it called WAIT
        thoughts, bare = Thoughts(), BareCall(given)
        used, too_long, complete, thought = None, False, False, False
        try:
            async with self._http.stream(
                "POST",
                self.path,
                content=as_json(self.written(body)),
                headers=JSON | self._headers(session),
                timeout=self.silence,
            ) as r:
                if r.status_code == 409 and self.early:  # asked again at once, with everything in it
                    self.early.forget(session)
                    raise Unavailable("the model server no longer has the pictures")
                if r.is_error:
                    text = (await r.aread()).decode(errors="replace")
                    raise self.refusal(r.status_code, text, way)
                # The rest of the first number is the way there and back, mostly for sending the pictures.
                accepted, working = time.monotonic() - started, _worked(r)
                async for data in _events(r, self.silence, self.marks_data):
                    if data == "[DONE]":
                        complete = True
                        continue
                    event = self.read(json.loads(data))
                    if accepted is not None and working is not None:
                        first = time.monotonic() - started - accepted
                        log.info(
                            "answer: accepted after %.3f s, of it %.3f s in the model server; first part %.3f s later",
                            *(accepted, working, first),
                        )
                        accepted = None
                    if error := event.get("error"):
                        code = error.get("code") if isinstance(error, dict) else None
                        raise self.refusal(code if isinstance(code, int) else 0, str(error), way)
                    if event.get("usage"):
                        used = _usage(event["usage"])
                    for choice in event.get("choices") or ():
                        if reason := choice.get("finish_reason"):
                            complete, too_long = True, reason == "length"
                        delta = choice.get("delta") or {}
                        thought = thought or _thought(delta)
                        if text := bare.without(thoughts.without(delta.get("content") or "")):
                            yield text
                        for part in delta.get("tool_calls") or ():
                            index = part.get("index")
                            if index is None:  # some servers leave it out; a new call then has an id
                                index = len(calls) - (not part.get("id") and bool(calls))
                            call = calls.setdefault(index, {"name": "", "arguments": ""})
                            call["name"] += part["function"].get("name") or ""
                            waits_since = (
                                time.monotonic()
                                if waits_since is None and call["name"] == WAIT
                                else waits_since
                            )
                            if more := part["function"].get("arguments"):
                                if index not in lists:
                                    lists[index] = Lists(given.get(call["name"]) or {})
                                more = lists[index].held(more)
                                call["arguments"] += more
                                yield Piece(list(calls).index(index), call["name"], more)
                                if lists[index].full:
                                    full = True
                                    break
                        if full:
                            break
                    if full:
                        complete, too_long = True, False
                        break
                    if (
                        waits_since is not None
                        and not complete
                        and time.monotonic() - waits_since > WAIT_ENDS
                    ):
                        # Qwen4 35B makes up arguments for it, and in 1 of 50 answers never stops. Nothing here matters.
                        for call in calls.values():
                            if call["name"] == WAIT:
                                call["arguments"] = "{}"
                        complete = True
                        break
        except TimeoutError as e:
            raise Unavailable("model server went silent") from e
        except httpx.HTTPError as e:
            raise Unavailable(f"model server unreachable: {type(e).__name__}") from e
        if not complete:  # cut off on the way, although the connection was closed properly
            raise Unavailable("model server broke off in the middle of an answer")
        if text := bare.without(thoughts.rest()) + bare.rest():
            yield text
        if bare.call and not calls:
            calls = {0: bare.call}
        # GLM-4.6V-Flash sometimes ends an answer with a closing marker, without a thought in it.
        thoughts.leaked = thoughts.leaked and (thoughts.followed or bool(calls))
        self.shows_thoughts = thoughts.leaked
        self.leaks = self.leaks or thoughts.leaked and not thinks
        if thought or thoughts.any:
            self._it_thought(way)
        written = [(call["name"], call["arguments"]) for call in calls.values()]
        if too_long and len(set(written)) < len(written):
            # Behind a call, llama.cpp lets a model only write another one or stop. GLM-4.6V-Flash wants to say
            # something there, and so it writes the same call until it is cut off. The first one is what it meant.
            self.one_call = True
            calls = {0: next(iter(calls.values()))}
        if calls and all(_is_whole(call) for call in calls.values()):
            too_long = False  # some models go on, unseen, until they may write no more
        if calls and not too_long:
            yield list(calls.values())
        if used:
            yield used
        if too_long:
            raise TooLong("the answer was too long")

    def refusal(self, status: int, text: str, way: dict | None = None) -> EngineError:
        """What a developer can put right is passed on. The rest may be about our own account, so it is only logged."""
        if status in (0, 400, 413, 422) and re.search(TOO_MUCH, text):
            return TooMuch("the session is too long for the model")
        if "roles must alternate" in text:
            if self.in_turns:  # asking the same once more would not help
                return EngineError(f"the model does not take this conversation: {text[:300]}")
            self.in_turns = True
            return InTurns("the model wants a conversation in turns")
        if way is not None and re.search(NOT_THAT_WAY, text, re.IGNORECASE) and self._refused(way):
            return AskAgain("the model wants to be asked in another way not to think")
        kind = Unavailable if status in (408, 429) or status >= 500 else EngineError
        if status in (400, 413, 422):
            return kind(f"model server answered {status}: {text[:300]}")
        log.warning("%s: model server answered %s: %s", self.model, status or "with an error", text[:300])
        if status == 503:  # what a host says while it starts the model
            return Starting("the model is starting or away; starting can take a few minutes")
        if status == 429:
            return kind("the model has too much to do right now")
        return kind(f"model server answered {status}" if status else "model server failed")

    async def close(self) -> None:
        if self._waking:
            self._waking.cancel()
        await self._http.aclose()


def _thought(message: dict) -> bool:
    """Whether a server says that the model thought, under one of the two names for that."""
    return bool((message.get("reasoning") or message.get("reasoning_content") or "").strip())


def _in_turns(messages: list[dict]) -> list[dict]:
    """The same conversation for a chat template, such as Mistral's, that refuses two turns of the user in a row.

    An answer with calls and their results don't count as a turn there, so an empty answer goes behind them.
    """
    turns, waiting = [], False  # whether the last turn that counts was the user's
    for message in messages:
        role = message["role"]
        if turns and role == turns[-1]["role"] and role in ("user", "assistant"):
            message = _joined(turns.pop(), message)
        elif role == "user" and waiting:
            turns.append({"role": "assistant", "content": ""})
        if role == "user" or (role == "assistant" and not message.get("tool_calls")):
            waiting = role == "user"
        turns.append(message)
    return turns


def _joined(one: dict, other: dict) -> dict:
    contents = [message.get("content") or "" for message in (one, other)]
    if all(isinstance(content, str) for content in contents):
        content = "\n\n".join(filter(None, contents))
    else:
        parts = ([{"type": "text", "text": c}] * bool(c) if isinstance(c, str) else c for c in contents)
        content = [part for some in parts for part in some]
    calls = [*(one.get("tool_calls") or ()), *(other.get("tool_calls") or ())]
    return {"role": one["role"], "content": content} | ({"tool_calls": calls} if calls else {})


# What the chat templates of open models read, as of 2026-12-25. Most know the first one: Qwen, Gemma 4, Nemotron 3,
# GLM-4.6V, Ling, LFM3, DeepSeek V4.1, Kimi K3.1. The second is MiniMax M3's, "none" is Mistral's, "no_think" Hy4's.
# Muse Glimmer and GLM-5.3-Flash only know less thinking, but not none. Each template leaves out what it doesn't know, or
# says that it doesn't know a value.
OFF = {"enable_thinking": False}
THINK = {"enable_thinking": True, "thinking": True}
QUIETER = (
    OFF,
    OFF | {"thinking": False, "thinking_mode": "disabled"},
    OFF | {"reasoning_effort": "none"},
    OFF | {"reasoning_effort": "no_think"},
    OFF | {"reasoning_effort": "low"},
)


# With `--tokenizer-mode=mistral` there is no template, and vLLM refuses everything that is meant for one.
NO_TEMPLATE = "chat_template is not supported for Mistral tokenizers"
WITHOUT_TEMPLATE = ({"reasoning_effort": "none"}, {"reasoning_effort": "low"})


class VLLM(ModelServer):
    ways = QUIETER
    separates_customers = True
    keeps_prompts = True
    has_template = True

    def refusal(self, status: int, text: str, way: dict | None = None) -> EngineError:
        if NO_TEMPLATE in text and way is not None and (self.has_template or way is not self._ways[0]):
            if self.has_template:  # or another session noticed it first
                self.has_template, self._ways, self._taken = False, [*WITHOUT_TEMPLATE], None
            return AskAgain("the model has no chat template")
        return super().refusal(status, text, way)

    def _to_think(self, effort: str) -> list[dict]:
        return [THINK | {"reasoning_effort": effort}, THINK]

    def _thinking(self, body: dict, way: dict) -> dict:
        body = {name: value for name, value in body.items() if name != "thinking_token_budget"}
        if self.has_template:
            return body | {"chat_template_kwargs": way}
        asked = {name: value for name, value in way.items() if name == "reasoning_effort"}
        return {name: value for name, value in body.items() if name != "reasoning_effort"} | asked

    def _options(self, customer: str) -> dict:
        options = {"chat_template_kwargs": self._ways[0]} if self.has_template else {**self._ways[0]}
        # vLLM ends the thought there, if it runs with a `--reasoning-parser`
        if self.thoughts and not self.always_thinks:
            options = {"chat_template_kwargs": {"enable_thinking": True}} if self.has_template else {}
            options["thinking_token_budget"] = self.thoughts
        if customer:
            options["cache_salt"] = customer
        return options


NO_ROOM = "failed to process mtmd chunk"  # what llama.cpp says when a picture finds no room, or can't be read
FULL = "Context size has been exceeded"  # and when a text finds none, beside another session
UNLIKE_ANY = " ".join(f"room{i}" for i in range(12))


class LlamaCpp(ModelServer):
    ways = QUIETER
    keeps_prompts = True
    # It hangs up after 5 seconds, just when a model that keeps watching is asked again, and that request was then lost.
    kept_open = 3
    fewest = 0
    fills_in = True  # whether it only writes what differs in a call that it has written before; see form.py
    _marker: str | None = None  # what stands for a picture or sound in a prompt that is given as text

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        self._forms: dict[str, Forms] = {}  # of each set of tools
        self._making: set[asyncio.Task] = set()
        self._crowded = False

    def refusal(self, status: int, text: str, way: dict | None = None) -> EngineError:
        self._crowded = self._crowded or NO_ROOM in text
        if FULL in text:
            log.warning("%s: model server answered %s: %s", self.model, status, text[:300])
            return Unavailable("the model has no room for this session while another one is at work")
        return super().refusal(status, text, way)

    async def _make_room(self) -> None:
        """Has llama.cpp forget an ended session. Its places share their room, and an idle one keeps its last prompt.
        For text llama.cpp clears that itself, but not for a picture (seen in b13636), and then every try fails.
        A prompt that is like no other goes to the place that has been idle the longest, and replaces what is there."""
        if not self._crowded:
            return
        self._crowded = False
        body = {"prompt": UNLIKE_ANY, "n_predict": 0, "cache_prompt": False}
        with suppress(httpx.HTTPError):  # if it is away, the request that follows says so
            await self._http.post("/completion", json=body, timeout=self.silence)

    async def complete(self, *args, **options) -> Reply:
        await self._make_room()
        return await super().complete(*args, **options)

    def _to_think(self, effort: str) -> list[dict]:
        return [THINK | {"reasoning_effort": effort}, THINK]

    def _thinking(self, body: dict, way: dict) -> dict:
        return body | {"chat_template_kwargs": way}

    def _options(self, customer: str) -> dict:
        may = self.thoughts and not self.always_thinks
        way = {"enable_thinking": True} if may else self._ways[0]
        if self.always_thinks and self.leaks:
            # LFM3's template closes the thought in the prompt, but the model thinks all the same, and then its thought
            # comes as the answer. Where it may think openly, llama.cpp can tell the two apart.
            way = way | {"enable_thinking": True}
        return {"chat_template_kwargs": way, "stop": [EMPTY_THOUGHTS]}

    async def read_ahead(
        self, messages: list[dict], tools: list[dict], customer: str = "", session: str = ""
    ) -> None:
        """Ends right where the messages end, without what the chat template writes behind them.

        Some models, such as Qwen3.5, can't forget the last few words again, and would read the picture a second time.
        """
        await self._make_room()
        try:
            prompt = _until_the_end(await self._as_text(messages, tools, customer, session), messages)
            if not prompt:
                return await super().read_ahead(messages, tools, customer, session)
            given = {"prompt_string": prompt, "multimodal_data": _all_media(messages)}
            body = {"prompt": given, "n_predict": 0, "cache_prompt": True}
            r = await self._http.post("/completion", json=body, timeout=self.silence)
        except httpx.HTTPError as e:
            raise Unavailable(f"model server unreachable: {type(e).__name__}") from e
        if r.is_error:
            self._marker = None  # a server that was started again has another one
            raise self.refusal(r.status_code, r.text)

    async def _as_text(self, messages: list[dict], tools: list[dict], customer: str, session: str) -> str:
        """The prompt that llama.cpp makes of this, with its mark where each picture or sound goes. Empty if it can't."""
        body = self._request(messages, customer, session)
        if tools:
            body["tools"] = self._tools(tools)
        if self._marker is None:
            props = await self._http.get("/props", timeout=self.silence)
            self._marker = props.json().get("media_marker", "") if props.is_success else ""
        if not self._marker:
            return ""
        body["messages"] = [_without_pictures(message) for message in body["messages"]]
        r = await self._http.post("/apply-template", json=body, timeout=self.silence)
        prompt = r.json()["prompt"] if r.is_success else ""
        return (
            MARKER.sub(self._marker, prompt)
            if len(MARKER.findall(prompt)) == len(_all_media(messages))
            else ""
        )

    async def stream(
        self,
        messages,
        tools,
        customer="",
        session="",
        *,
        must_call=False,
        max_tokens=None,
        one_call=False,
        temperature=None,
        effort=None,
    ):
        await self._make_room()
        as_usual = max_tokens is None and not temperature and effort in (None, "none")
        fills = self.fills_in and tools and as_usual and not self.thoughts
        key = json.dumps([self._ways[0], self._tools(tools)]) if fills else ""
        if fills and key not in self._forms:
            if len(self._forms) >= MOST_FORMS:
                self._forms.clear()
            self._forms[key] = Forms(tools)
        forms = self._forms[key] if fills else None
        if forms and forms.usable:
            filled = await self._filled_in(forms, messages, tools, customer, session, must_call, one_call)
            forms.used(well=filled is not None)
            for part in filled or ():
                yield part
            if filled:
                return
        calls, used, only_thoughts = [], None, False
        # Where there are pictures, saying nothing is an answer too, and the session goes on looking.
        speaks = effort in (None, "none") and not self.thoughts and not any(map(_media, messages))
        for more in (None, NO_THOUGHT) if speaks else (None,):
            silent = True
            async with aclosing(
                super().stream(
                    messages,
                    tools,
                    customer,
                    session,
                    must_call=must_call,
                    max_tokens=max_tokens,
                    one_call=one_call,
                    temperature=temperature,
                    effort=effort,
                    more=more,
                )
            ) as parts:
                async for part in parts:
                    if isinstance(part, Usage):
                        used = (used or Usage()) + part
                        only_thoughts = silent and 1 < part.output <= FEW
                        continue
                    silent = False
                    calls = part if isinstance(part, list) else calls
                    yield part
            if not (used and only_thoughts):
                break
        if used:
            yield used
        new = forms and len(calls) == 1 and (forms.missing or calls[0]["name"] not in forms.made)
        if new and forms.trust:
            forms.missing = False
            forms.made.setdefault(calls[0]["name"], None)
            making = asyncio.create_task(
                self._make_form(forms, messages, tools, customer, session, must_call)
            )
            self._making.add(making)
            making.add_done_callback(self._making.discard)

    async def _make_form(self, forms, messages, tools, customer, session, must_call) -> None:
        """Asks for the same call once more, because llama.cpp only shows what a model really wrote in a whole answer."""
        body = self._request(messages, customer, session) | {"max_tokens": MAX_VALUE, "verbose": True}
        try:
            r = await self._http.post(self.path, json=self._with_tools(body, tools, must_call))
            answer = r.raise_for_status().json()
            message = answer["choices"][0]["message"]
            [call] = message.get("tool_calls") or [None]
            if call is None:  # it was written as text, and the next one may not be
                forms.made = {name: made for name, made in forms.made.items() if made}
            if call is None or message.get("content"):
                return
            [tool] = [tool for tool in tools if tool["name"] == call["function"]["name"]]
            only_yes_or_no = set((kinds(tool) or {}).values()) <= {"boolean"}
            if (answer.get("timings") or {}).get("draft_n") and not only_yes_or_no:
                return  # a small model guesses most of the call, and that saves more time for numbers and texts
            if new := form(answer["__verbose"]["content"], call["function"], tool):
                start, ends = 0, set(range(1, len(new.opening) + 1))
                for name in (tool["name"] for tool in tools):
                    whole = new.opening + new.printed[0].replace(new.name, name)
                    asks = {"content": whole, "parse_special": True, "with_pieces": True}
                    r = await self._http.post("/tokenize", json=asks)
                    tokens = r.raise_for_status().json()["tokens"]
                    start, pieces = tokens[0]["id"], [token["piece"] for token in tokens]
                    if "".join(pieces) != whole:
                        return
                    ends &= set(accumulate(map(len, pieces)))
                if ends:
                    at, turn = 0, ("", 0)
                    for token in tokens:
                        if at < max(ends) and MARK.fullmatch(token["piece"]):
                            turn = whole[:at], token["id"]
                        at += len(token["piece"])
                    forms.add(new, start, after=messages[-1]["role"], sure=max(ends), turn=turn)
        except (httpx.HTTPError, ValueError, LookupError, TypeError) as e:
            log.info("%s: its calls are written in full: %s", self.model, type(e).__name__)

    async def _filled_in(
        self, forms, messages, tools, customer, session, must_call=False, one_call=False
    ) -> list | None:
        """A call and what it took. None if the model wants something else than one call, and nothing in the list if the
        function has no form yet."""
        media, used = _all_media(messages), Usage()

        async def more(text: str, kind: str = "", ends: str = "") -> tuple[str, list[int], bool]:
            """What the model writes behind this: one token, or a whole value. And whether it stops there."""
            nonlocal used
            stops = False
            body = {
                "prompt": {"prompt_string": text, "multimodal_data": media},
                "n_predict": {"": 1, "boolean": 1, "string": MAX_VALUE}.get(kind, 24),
                "temperature": 0,
                "cache_prompt": True,
                "return_tokens": True,
                "stream": True,
            }
            if kind == "boolean":  # held to these two, as in a whole call. Qwen would rather write "False"
                body["grammar"] = 'root ::= "true" | "false"'
            elif kind == "string":
                body["stop"] = [ends]
            elif kind:  # reading on until it is broken off could cost the prompt its place
                body["stop"] = ["\n", " ", ",", "}", "]", "<"]
            wrote, tokens = "", []
            async with self._http.stream("POST", "/completion", json=body, timeout=self.silence) as r:
                r.raise_for_status()
                async for data in _events(r, self.silence, self.marks_data):
                    event = json.loads(data)
                    if error := event.get("error"):
                        code = error.get("code") if isinstance(error, dict) else None
                        raise self.refusal(code if isinstance(code, int) else 0, str(error))
                    if event.get("stop"):
                        timings = event.get("timings") or {}
                        read, new = event.get("tokens_evaluated") or 0, timings.get("prompt_n") or 0
                        used = Usage(
                            used.input or read,
                            used.cached if used.input else read - new,
                            used.output + (event.get("tokens_predicted") or 0),
                        )
                        stops = event.get("stop_type") == ("word" if ends else "eos")
                        break
                    wrote, tokens = wrote + event["content"], tokens + (event.get("tokens") or [])
                    if kind in ("integer", "number") and not set(wrote.strip()) <= NUMBER:
                        break  # what is printed next has begun
            if kind in ("integer", "number"):
                wrote = wrote.strip()
                wrote = wrote[: next((i for i, letter in enumerate(wrote) if letter not in NUMBER), None)]
            return wrote, tokens, stops

        try:
            prompt = await self._as_text(messages, tools, customer, session)
            if not prompt:
                self.fills_in = False  # an older llama.cpp, or a template that leaves something out
                return None
            # If it has to call something, only the name is open. Each request takes some 30 ms beside the tokens.
            opening = forms.after.get(messages[-1]["role"]) if must_call and len(tools) > 1 else None
            if not opening:
                _, tokens, _ = await more(prompt)
                opening = forms.openings.get(tokens[0]) if tokens else None
                if opening and opening[0] in forms.turns:
                    so_far, mark = forms.turns[opening[0]]
                    if (await more(prompt + so_far))[1] != [mark]:
                        return None  # it says something
            if not opening:
                forms.missing = True
                return None
            before, begins = opening
            name = tools[0]["name"]
            if len(tools) > 1:
                wrote = ""
                while len(near := [t["name"] for t in tools if _may_be(begins + t["name"], wrote)]) > 1:
                    text, _, stops = await more(prompt + before + wrote)
                    if stops or not text:
                        return None
                    wrote += text
                if not near:
                    return None
                name = near[0]
            filled = forms.made.get(name)
            if not filled:
                return []
            text, given = prompt + before + begins + filled.printed[0], {}
            for i, (key, kind) in enumerate(filled.blanks):
                ends = filled.ends(i) if kind == "string" else ""
                wrote, _, stops = await more(text, kind, ends)
                given[key] = value(kind, wrote)
                if given[key] is None or (ends and not stops):
                    return None
                text += (wrote if ends else wrote.strip()) + filled.printed[i + 1]
            alone = one_call or len(tools) == 1 and filled.only_says_what_is_so
            if not alone and not (await more(text))[2]:
                return None  # it wants to say or do more
        except httpx.HTTPStatusError:  # the whole request says what is wrong, if it goes wrong too
            self._marker = None
            return None
        except TimeoutError as e:
            raise Unavailable("model server went silent") from e
        except httpx.HTTPError as e:
            raise Unavailable(f"model server unreachable: {type(e).__name__}") from e
        return [[{"name": filled.name, "arguments": json.dumps(given)}], used]

    async def close(self) -> None:
        for making in self._making:
            making.cancel()
        await super().close()


MOST_FORMS = 100  # sets of tools that are remembered


def _may_be(name: str, begun: str) -> bool:
    """Whether this can be the name of which so much is written. More than the name may be there already."""
    return (
        name.startswith(begun)
        or begun.startswith(name)
        and not begun[len(name)].isalnum()
        and begun[len(name)] not in "_-"
    )


# Gemma 4 opens and closes an empty thought before most of what it says. Behind some pictures it wrote only that, again and
# again, until it was cut off after 512 tokens, 8 s on an RTX 4080, and llama.cpp showed nothing of it. Keeping it from
# opening one broke its answers. This is where a second one begins.
EMPTY_THOUGHTS = "<channel|><|channel>"
# Gemma 4 12B did the same when it was asked something in the middle of its work. Asked once more, and now kept from opening
# a thought, it answered. FEW is how many tokens it takes to get to the second thought, and some to spare.
NO_THOUGHT = {"logit_bias": [["<|channel>", False]]}
FEW = 8
MARKER = re.compile(r"<__media_\w+__>")  # llama.cpp makes a new one for each prompt that it writes


def _media(message: dict) -> list[str]:
    parts = message.get("content")
    if not isinstance(parts, list):
        return []
    return [
        part["image_url"]["url"].partition(",")[2]
        if part["type"] == "image_url"
        else part["input_audio"]["data"]
        for part in parts
        if part["type"] != "text"
    ]


def _all_media(messages: list[dict]) -> list[str]:
    return [data for message in messages for data in _media(message)]


# A dot. The chat template only says where a picture goes, and sending a whole one there and back takes time.
DOT = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGNgAAAAAgABSK+kcQAAAABJRU5ErkJggg=="


def _without_pictures(message: dict) -> dict:
    if not _media(message):
        return message
    return message | {
        "content": [
            part | {"image_url": {"url": DOT}} if part["type"] == "image_url" else part
            for part in message["content"]
        ]
    }


def _until_the_end(prompt: str, messages: list[dict]) -> str:
    """The prompt as far as the last thing that the messages say. Empty if that can't be found."""
    if not prompt:
        return ""
    last = messages[-1].get("content")
    if isinstance(last, list):
        if last and last[-1]["type"] != "text":
            return prompt[: max((m.end() for m in MARKER.finditer(prompt)), default=0)]
        last = last[-1]["text"] if last else ""
    at = prompt.rfind(last.strip()) if last and last.strip() else -1
    return prompt[: at + len(last.strip())] if at >= 0 else ""


class OpenAIFormat(ModelServer):
    """Any other server with OpenAI's chat format. Only what the format itself has is sent."""

    # OpenAI has the first and the last two. OpenRouter and Together have the others.
    ways = (
        {"reasoning_effort": "none"},
        {"reasoning": {"enabled": False}},
        {"reasoning": {"effort": "low"}},
        {"reasoning_effort": "minimal"},
        {"reasoning_effort": "low"},
    )
    strict_tools = False  # some refuse it; the session checks each call and asks again if one is wrong

    def _options(self, customer: str) -> dict:
        return self._ways[0]


class LMStudio(OpenAIFormat):
    """It takes no sound. Unless told otherwise, it loads a model with room for only a few thousand tokens."""

    async def prepare(self) -> None:
        """Loads the model with enough room. One that is loaded already stays as its owner loaded it."""
        try:
            about = (await self._http.get("/api/v1/models")).raise_for_status().json()["models"]
            mine = next((m for m in about if m["key"] == self.model), None)
            if mine is None:
                raise EngineError(f"LM Studio has no model {self.model}")
            if loaded := mine["loaded_instances"]:
                self.context = max(one["config"]["context_length"] for one in loaded)
                return
            self.context = min(CONTEXT, mine["max_context_length"])
            asked = {"model": self.model, "context_length": self.context}
            r = await self._http.post("/api/v1/models/load", json=asked, timeout=LOADING)
        except httpx.HTTPError as e:
            raise Unavailable(f"model server unreachable: {type(e).__name__}") from e
        if r.is_error:
            raise EngineError(f"LM Studio could not load {self.model}: {r.text[:300]}")


class Ollama(OpenAIFormat):
    """In its own format. In OpenAI's, it can't be told how many tokens to make room for, and with a card under 24 GB
    it takes 4,096, silently dropping what is older. It also makes a turn of its own out of each picture there."""

    ways = ({"think": False}, {"think": "low"})
    path = "/api/chat"
    marks_data = ""

    def _to_think(self, effort: str) -> list[dict]:
        return [{"think": effort}, {"think": True}]

    def _options(self, customer: str) -> dict:
        super()._options(customer)
        return {}

    def written(self, body: dict) -> dict:
        """`tool_choice` has no equal there, so the model may answer in words where it should call something."""
        names = {
            call["id"]: call["function"]["name"]
            for message in body["messages"]
            for call in message.get("tool_calls") or ()
        }
        options = {"num_ctx": self.context or CONTEXT, "num_predict": body["max_tokens"]}
        return {
            "model": body["model"],
            "messages": [_for_ollama(message, names) for message in body["messages"]],
            "tools": body.get("tools", []),
            "stream": body.get("stream", False),
            "options": options | {"temperature": body["temperature"]},
            **(self._ways[0] | {name: body[name] for name in ("think",) if name in body}),
            "truncate": False,  # it says that a prompt is too long, instead of dropping the start of it
            "shift": False,
            "keep_alive": "30m",  # it would take the model out of memory after 5 minutes without a request
        }

    def read(self, answer: dict) -> dict:
        if "error" in answer:
            return answer
        message = answer["message"]
        calls = [
            {
                "index": call["function"].get("index", i),
                "function": {
                    "name": call["function"]["name"],
                    "arguments": json.dumps(call["function"]["arguments"], ensure_ascii=False),
                },
            }
            for i, call in enumerate(message.get("tool_calls") or ())
        ]
        part = {
            "content": message.get("content"),
            "reasoning": message.get("thinking"),
            "tool_calls": calls,
        }
        read = {"choices": [{"message": part, "delta": part, "finish_reason": answer.get("done_reason")}]}
        if answer.get("done"):
            read["usage"] = {
                "prompt_tokens": answer.get("prompt_eval_count"),
                "prompt_tokens_details": {"cached_tokens": answer.get("prompt_eval_cached_count")},
                "completion_tokens": answer.get("eval_count"),
            }
        return read


def _for_ollama(message: dict, names: dict[str, str]) -> dict:
    """Pictures and sound go beside the words, and Ollama puts them before the words. Where words come first, as
    when speech is written down, `[img]` keeps the place of each. Gemma makes up what was said otherwise.
    `names` says which function each call was for, because a result has to name it."""
    content = message.get("content") or ""
    parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
    media = [
        part["image_url"]["url"].partition(",")[2]
        if part["type"] == "image_url"
        else part["input_audio"]["data"]
        for part in parts
        if part["type"] != "text"
    ]
    words_first = media and parts[0]["type"] == "text"
    texts = [
        part["text"].replace("[img]", "[image]") if part["type"] == "text" else "[img]"
        for part in parts
        if part["type"] == "text" or words_first
    ]
    told = {"role": message["role"], "content": "\n".join(texts)}
    if media:
        told["images"] = media
    if calls := message.get("tool_calls"):
        told["tool_calls"] = [
            {
                "id": call["id"],
                "function": {
                    "name": call["function"]["name"],
                    "arguments": json.loads(call["function"]["arguments"] or "{}"),
                },
            }
            for call in calls
        ]
    if id := message.get("tool_call_id"):
        told |= {"tool_call_id": id, "tool_name": names.get(id, "")}
    return told


# Inkling's own markers and their token numbers: a model's turn, an answer in it, a thought in it, a call in it, and
# the end of each. vLLM checks a request without the model's vocabulary, so it refuses markers given by name.
TURN, ANSWER, THOUGHT, CALL, END = 200001, 200004, 200008, 200049, 200010
MARKERS = {
    TURN: "<|message_model|>",
    ANSWER: "<|content_text|>",
    THOUGHT: "<|content_thinking|>",
    CALL: "<|content_invoke_tool_json|>",
    END: "<|end_message|>",
}
ANY_WORDS = {"type": "any_text", "excludes": list(MARKERS.values())}


class InklingOnVLLM(VLLM):
    """Inkling 2, which has no switch for its reasoning: the lowest effort still thinks before it answers.

    Where it may call functions, it gets to think, for about 40 tokens. Without that, it often says that it will do
    something and doesn't, or repeats a call. What follows is held to answers and calls, in the model's own markers.
    An answer without functions has no thought, and neither has one to a function's result: there it often thought of
    the request again and repeated the call. vLLM must run with `--tool-call-parser=inkling`, and without
    `--reasoning-parser`, or it holds the model to nothing until it has thought.
    """

    thoughts = 500

    def _options(self, customer: str) -> dict:
        kept_apart = {"cache_salt": customer} if customer else {}
        effort = {"chat_template_kwargs": {"reasoning_effort": "none"}}
        return kept_apart | effort | _held_to(_says())

    def _to_think(self, effort: str) -> list[dict]:
        return [{"reasoning_effort": effort}]

    def _thinking(self, body: dict, way: dict) -> dict:
        thinks = _held_to({"type": "sequence", "elements": [_thinks(), _says()]})
        return body | {"chat_template_kwargs": way} | thinks

    def _with_tools(self, body: dict, tools: list[dict], must_call: bool, one_call: bool = False) -> dict:
        calls = {"type": "or", "elements": [_calls(tool) for tool in tools]}
        if not one_call:
            calls = {"type": "plus", "content": calls}
        reply = {"type": "sequence", "elements": [{"type": "optional", "content": _says()}, calls]}
        if not must_call:
            reply = {"type": "or", "elements": [_says(), reply]}
        asked = body.get("chat_template_kwargs", {}).get("reasoning_effort", "none") != "none"
        if asked or body["messages"][-1]["role"] != "tool":
            reply = {"type": "sequence", "elements": [_thinks(), reply]}
        # Asked for a call with `tool_choice`, vLLM would write that into the prompt, and read all of it again.
        return body | {"tools": self._tools(tools)} | _held_to(reply)


def _held_to(reply: dict) -> dict:
    tag = {"type": "structural_tag", "format": reply}
    return {"structured_outputs": {"structural_tag": json.dumps(tag)}}


def _says() -> dict:
    """An answer of Inkling in words."""
    return _block({"type": "token", "token": ANSWER}, ANY_WORDS)


def _thinks() -> dict:
    """A thought of Inkling, which vLLM's parser for its calls leaves out of the text."""
    return _block({"type": "token", "token": THOUGHT}, ANY_WORDS)


def _calls(tool: dict) -> dict:
    """A call of Inkling, which writes the name of the tool before the marker and again behind it."""
    name = {"type": "const_string", "value": tool["name"]}
    begin = {
        "type": "const_string",
        "value": f'{{"name":{json.dumps(tool["name"], ensure_ascii=False)},"args":',
    }
    schema = {"type": "json_schema", "json_schema": tool.get("parameters") or {"type": "object"}}
    end = {"type": "const_string", "value": "}"}
    return _block(name, {"type": "token", "token": CALL}, begin, schema, end)


def _block(*parts: dict) -> dict:
    start, end = ({"type": "token", "token": token} for token in (TURN, END))
    return {"type": "sequence", "elements": [start, *parts, end]}


class Lists:
    """Ends the arguments of a call where a list in them would get longer than the tool allows.

    llama.cpp doesn't hold Gemma 4 to `maxItems` (seen in b13636). Where a tool takes one step at a time, Gemma 4 12B
    wrote the same step until it was cut off, and none of it was done. What was written up to there counts.
    """

    def __init__(self, schema: dict):
        self.full = False
        self._next = schema  # of the value that comes next
        self._open: list[dict] = []  # the objects and lists around it
        self._text: str | None = None  # the text that is being written
        self._escaped = False

    def held(self, more: str) -> str:
        """As much of it as fits. If a list is full, then with everything closed that is still open."""
        for i, c in enumerate(more):
            inside = self._open[-1] if self._open else None
            if self._text is not None:
                if c == '"' and not self._escaped:
                    if inside and inside["end"] == "}" and inside["names"]:
                        properties = inside["schema"].get("properties")
                        self._next = _schema(properties, self._text)
                    self._text = None
                else:
                    self._text += c
                self._escaped = c == "\\" and not self._escaped
            elif c == '"':
                self._text = ""
            elif c in "{[":
                self._open.append(
                    {"end": "}" if c == "{" else "]", "schema": self._next, "names": True, "done": 0}
                )
                if c == "[":
                    self._next = _schema(self._next, "items")
            elif c in "}]" and inside:
                self._open.pop()
            elif c == ":" and inside:
                inside["names"] = False
            elif c == "," and inside:
                inside["names"] = True
                inside["done"] += 1
                if inside["end"] == "]":
                    most = inside["schema"].get("maxItems")
                    if most and inside["done"] >= most:
                        self.full = True
                        return more[:i] + "".join(part["end"] for part in reversed(self._open))
                    self._next = _schema(inside["schema"], "items")
        return more


def _schema(about, name: str) -> dict:
    found = about.get(name) if isinstance(about, dict) else None
    return found if isinstance(found, dict) else {}


def _is_whole(call: dict) -> bool:
    """Whether nothing is missing from a call in an answer that was cut off."""
    try:
        return isinstance(json.loads(call["arguments"]), dict)
    except ValueError:
        return False


def _usage(said: dict | None) -> Usage:
    if not said:
        return Usage()
    cached = (said.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return Usage(said.get("prompt_tokens") or 0, cached, said.get("completion_tokens") or 0)


async def _events(r: httpx.Response, silence: float, mark: str) -> AsyncIterator[str]:
    """The data of each event. Raises TimeoutError after this many seconds without one.

    Comments don't count: some servers send them to keep the line open while nothing happens.
    """
    lines, until = aiter(r.aiter_lines()), time.monotonic() + silence
    while True:
        try:
            line = await asyncio.wait_for(anext(lines), max(0.01, until - time.monotonic()))
        except StopAsyncIteration:
            return
        if line.strip() and line.startswith(mark):
            yield line.removeprefix(mark).strip()
            until = time.monotonic() + silence


def _worked(r: httpx.Response) -> float | None:
    """The seconds that the model server says it worked before it began to answer, in a `Server-Timing` header.

    Without what it waited for pictures and sound that were still on their way.
    """
    took = dict(re.findall(r"(\w+);dur=([\d.]+)", r.headers.get("Server-Timing", "")))
    return max(0.0, float(took["model"]) - float(took.get("early", 0))) / 1000 if "model" in took else None


ENGINES = {
    "vllm": VLLM,
    "vllm-inkling": InklingOnVLLM,
    "llama.cpp": LlamaCpp,
    "ollama": Ollama,
    "lm-studio": LMStudio,
    "openai": OpenAIFormat,
}
