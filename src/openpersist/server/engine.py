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
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import ClassVar
from urllib.parse import urlsplit

import httpx

from openpersist import actions
from openpersist.server.early import Early

log = logging.getLogger(__name__)

LOADING = 600  # seconds that a large model may take to be loaded from a slow disk
SILENCE = 10  # seconds that a model server may say nothing while it answers, before it is asked again
# Kept open between answers, because a new connection to a server far away costs several trips there and back.
LIMITS = httpx.Limits(keepalive_expiry=300)
# How llama.cpp, vLLM and OpenAI's format say that a prompt has too many tokens.
TOO_MUCH = r"exceed_context_size|exceeds the available context|context_length_exceeded|maximum (context|model|input) length"
ENOUGH = 12_288  # tokens; with less room than this, a session forgets early
CONTEXT = (
    14_336  # tokens; room for the prompt that the service builds with 6 frames, and for writing down speech
)
MAX_REPLY = 512  # tokens in one answer with text and tool calls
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


class Thoughts:
    """Takes the model's thoughts out of its text while that is still being written.

    Gemma 4 opens an empty thought before it answers. Its chat template writes that for it at the start of a turn,
    but not right after a tool's result, so there the model writes it itself, in the middle of its answer.
    """

    START, END = "<|channel>", "<channel|>"

    def __init__(self):
        self._held, self._thinking, self._begun = "", False, False

    def without(self, text: str) -> str:
        """What of the text so far can be passed on. The start of a marker is held back until it is clear."""
        self._held += text
        kept = ""
        while True:
            marker = self.END if self._thinking else self.START
            before, found, rest = self._held.partition(marker)
            if not found:
                break
            kept += "" if self._thinking else before
            self._held, self._thinking = rest, not self._thinking
        start = next((n for n in range(len(marker) - 1, 0, -1) if self._held.endswith(marker[:n])), 0)
        end = len(self._held) - start
        kept += "" if self._thinking else self._held[:end]
        self._held = self._held[end:]
        return self._first(kept)

    def rest(self) -> str:
        """What was held back, once no more text comes."""
        held, self._held = self._held, ""
        return "" if self._thinking else self._first(held)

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
    keeps_to_patterns = True  # whether `complete` can hold an answer to a pattern, as the browser agent needs
    strict_tools = True  # whether to ask that calls are held to the tool's schema
    hears = False  # whether the model takes audio
    silence = SILENCE  # seconds; more for a model on a slow computer
    ears: "ModelServer | None" = None  # writes speech down in place of the model itself
    follow = None  # writes speech down while it is being spoken, if it can; see words.py
    context: int | None = None  # tokens that a prompt and its answer can take, if we know
    ahead = False  # whether it is given frames to read before anyone asks for an answer; see ahead.py
    keeps_prompts = False  # whether it can do that, and it costs nobody money
    fewest = 1  # tokens that an answer must at least be allowed to have
    early: Early | None = None  # sends pictures and sound ahead of the request, to a server that keeps them
    company = ""  # who else gets what is sent to this server; empty if it is ours
    marks_data = "data:"  # what each line of a streamed answer begins with
    settings: ClassVar[
        dict[str, type]
    ] = {}  # what models.toml can say about this kind, besides what it can about all
    elsewhere = False  # whether it always is another company's, which clients must be told
    needs_url = True  # whether it is somewhere else than in this service
    picked = True  # whether clients can ask for it, or it only serves another model
    max_sessions: int | None = None  # at once on this model; None leaves it to the service's own limit

    def __init__(self, url: str, model: str, key: str = "", session_header: str = "", timeout: float = 60):
        """`session_header` names a header that keeps a session on one of several model servers, near its cache."""
        self.model, self._session_header = model, session_header
        self._http = http_to(url, key, timeout=timeout, limits=LIMITS)

    def _options(self, pattern: str | None, customer: str) -> dict:
        """How this server is told to keep to a pattern, to keep customers apart and not to think first."""
        raise NotImplementedError

    def _request(self, messages: list[dict], pattern: str | None, customer: str, session: str) -> dict:
        return {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            **self._options(pattern, customer),
        }

    def written(self, body: dict) -> dict:
        """A whole request, as this server takes it."""
        return body

    def read(self, answer: dict) -> dict:
        """A whole answer or a part of one, as OpenAI's format has it."""
        return answer

    async def prepare(self) -> None:
        """Gets the model ready, where that takes more than asking it something."""

    def _headers(self, session: str) -> dict:
        return {self._session_header: session} if self._session_header and session else {}

    def get_ready(self, part: dict, session: str, frame: bool = False) -> None:
        """Takes a picture or a recording that a request will probably need soon."""
        if self.early:
            self.early.send(part, session, frame)

    async def write_down(self, recordings: list[dict], customer: str = "", session: str = "") -> Reply:
        """What was said, in words. Takes the parts of one recording."""
        messages = [{"role": "user", "content": [{"type": "text", "text": WRITE_DOWN}, *recordings]}]
        return await self.complete(messages, 1_000, None, customer, session)

    async def complete(
        self,
        messages: list[dict],
        max_tokens: int,
        pattern: str | None = None,
        customer: str = "",
        session: str = "",
    ) -> Reply:
        started = time.monotonic()
        named = self.early.named(messages, session) if self.early else messages
        body = self._request(named, pattern, customer, session) | {"max_tokens": max_tokens}
        try:
            r = await self._http.post(self.path, json=self.written(body), headers=self._headers(session))
        except httpx.HTTPError as e:
            raise Unavailable(f"model server unreachable: {type(e).__name__}") from e
        if r.status_code == 409 and self.early:
            self.early.forget(session)
            return await self.complete(messages, max_tokens, pattern, customer, session)
        if r.is_error:
            raise self.refusal(r.status_code, r.text)
        total = time.monotonic() - started
        if (working := _worked(r)) is not None:
            kind = "note" if pattern == actions.NOTE else "decision"
            log.info("%s: %.3f s, of it %.3f s in the model server", kind, total, working)
        answer = self.read(r.json())
        reply = Reply(answer["choices"][0]["message"]["content"] or "")
        reply.used = _usage(answer.get("usage"))
        return reply

    def _tools(self, tools: list[dict]) -> list[dict]:
        # `strict` makes vLLM keep the arguments to the tool's schema. llama.cpp always does.
        strict = {"strict": True} if self.strict_tools else {}
        return [{"type": "function", "function": {**tool, **strict}} for tool in tools]

    async def read_ahead(
        self, messages: list[dict], tools: list[dict], customer: str = "", session: str = ""
    ) -> None:
        """Has the server read the start of a prompt, which it then still knows when the whole of it comes."""
        named = self.early.named(messages, session) if self.early else messages
        body = self._request(named, None, customer, session) | {"max_tokens": self.fewest}
        if tools:
            body["tools"] = self._tools(tools)
        try:
            r = await self._http.post(
                self.path, json=self.written(body), headers=self._headers(session), timeout=self.silence
            )
        except httpx.HTTPError as e:
            raise Unavailable(f"model server unreachable: {type(e).__name__}") from e
        if r.status_code == 409 and self.early:
            self.early.forget(session)
        if r.is_error:
            raise self.refusal(r.status_code, r.text)

    async def stream(
        self,
        messages: list[dict],
        tools: list[dict],
        customer: str = "",
        session: str = "",
        *,
        must_call: bool = False,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str | Piece | list[dict] | Usage]:
        """Answers in the model's own way of calling tools. With `must_call`, it can't answer in words alone.

        Yields text and calls as they are written, then a list of the whole calls if there are any, and what it used
        if the server says.
        """
        started = time.monotonic()
        if self.early:
            messages = self.early.named(messages, session)
        body = self._request(messages, None, customer, session) | {
            "max_tokens": max_tokens or MAX_REPLY,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            body["tools"] = self._tools(tools)
            if must_call:
                body["tool_choice"] = "required"
        calls: dict[int, dict] = {}
        thoughts = Thoughts()
        used, too_long, complete = None, False, False
        try:
            async with self._http.stream(
                "POST",
                self.path,
                json=self.written(body),
                headers=self._headers(session),
                timeout=self.silence,
            ) as r:
                if r.status_code == 409 and self.early:  # asked again at once, with everything in it
                    self.early.forget(session)
                    raise Unavailable("the model server no longer has the pictures")
                if r.is_error:
                    text = (await r.aread()).decode(errors="replace")
                    raise self.refusal(r.status_code, text)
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
                        raise self.refusal(code if isinstance(code, int) else 0, str(error))
                    if event.get("usage"):
                        used = _usage(event["usage"])
                    for choice in event.get("choices") or ():
                        if reason := choice.get("finish_reason"):
                            complete, too_long = True, reason == "length"
                        delta = choice.get("delta") or {}
                        if text := thoughts.without(delta.get("content") or ""):
                            yield text
                        for part in delta.get("tool_calls") or ():
                            index = part.get("index")
                            if index is None:  # some servers leave it out; a new call then has an id
                                index = len(calls) - (not part.get("id") and bool(calls))
                            call = calls.setdefault(index, {"name": "", "arguments": ""})
                            for key in call:
                                call[key] += part["function"].get(key) or ""
                            if more := part["function"].get("arguments"):
                                yield Piece(list(calls).index(index), call["name"], more)
        except TimeoutError as e:
            raise Unavailable("model server went silent") from e
        except httpx.HTTPError as e:
            raise Unavailable(f"model server unreachable: {type(e).__name__}") from e
        if not complete:  # cut off on the way, although the connection was closed properly
            raise Unavailable("model server broke off in the middle of an answer")
        if text := thoughts.rest():
            yield text
        if calls and not too_long:
            yield list(calls.values())
        if used:
            yield used
        if too_long:
            raise TooLong("the answer was too long")

    def refusal(self, status: int, text: str) -> EngineError:
        """What a developer can put right is passed on. The rest may be about our own account, so it is only logged."""
        if status in (0, 400, 413, 422) and re.search(TOO_MUCH, text):
            return TooMuch("the session is too long for the model")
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
        await self._http.aclose()


class VLLM(ModelServer):
    separates_customers = True
    keeps_prompts = True

    def _options(self, pattern: str | None, customer: str) -> dict:
        options = {"chat_template_kwargs": {"enable_thinking": False}}
        if pattern:
            options["structured_outputs"] = {"regex": pattern}
        if customer:
            options["cache_salt"] = customer
        return options


class LlamaCpp(ModelServer):
    keeps_prompts = True
    fewest = 0
    _marker: str | None = None  # what stands for a picture or sound in a prompt that is given as text

    def _options(self, pattern: str | None, customer: str) -> dict:
        held = {"grammar": grammar(pattern)} if pattern else {}
        return {"chat_template_kwargs": {"enable_thinking": False}, **held}

    async def read_ahead(
        self, messages: list[dict], tools: list[dict], customer: str = "", session: str = ""
    ) -> None:
        """Ends right where the messages end, without what the chat template writes behind them.

        Some models, such as Qwen3.5, can't forget the last few words again, and would read the picture a second time.
        """
        body = self._request(messages, None, customer, session)
        if tools:
            body["tools"] = self._tools(tools)
        try:
            if self._marker is None:
                props = await self._http.get("/props", timeout=self.silence)
                self._marker = props.json().get("media_marker", "") if props.is_success else ""
            prompt = ""
            if self._marker:
                r = await self._http.post("/apply-template", json=body, timeout=self.silence)
                prompt = _until_the_end(r.json()["prompt"], messages) if r.is_success else ""
            if not prompt:
                return await super().read_ahead(messages, tools, customer, session)
            given = {
                "prompt_string": MARKER.sub(self._marker, prompt),
                "multimodal_data": [data for message in messages for data in _media(message)],
            }
            body = {"prompt": given, "n_predict": 0, "cache_prompt": True}
            r = await self._http.post("/completion", json=body, timeout=self.silence)
        except httpx.HTTPError as e:
            raise Unavailable(f"model server unreachable: {type(e).__name__}") from e
        if r.is_error:
            raise self.refusal(r.status_code, r.text)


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


def _until_the_end(prompt: str, messages: list[dict]) -> str:
    """The prompt as far as the last thing that the messages say. Empty if that can't be found."""
    if len(MARKER.findall(prompt)) != sum(len(_media(message)) for message in messages):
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

    keeps_to_patterns = False
    strict_tools = False  # some refuse it; the session checks each call and asks again if one is wrong

    def _options(self, pattern: str | None, customer: str) -> dict:
        if pattern:
            raise EngineError(f"{self.model} can't be held to a pattern here")
        return {"reasoning_effort": "none"}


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

    path = "/api/chat"
    marks_data = ""

    def _options(self, pattern: str | None, customer: str) -> dict:
        super()._options(pattern, customer)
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
            "think": False,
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
        part = {"content": message.get("content"), "tool_calls": calls}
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


# Inkling's own markers and their token numbers: a model's turn, an answer in it, a thought in it, and the end
# of either. vLLM checks a request without the model's vocabulary, so it refuses markers given by name.
TURN, ANSWER, THOUGHT, END = 200001, 200004, 200008, 200010
MARKERS = {
    TURN: "<|message_model|>",
    ANSWER: "<|content_text|>",
    THOUGHT: "<|content_thinking|>",
    END: "<|end_message|>",
}


class InklingOnVLLM(VLLM):
    """Inkling 2, which has no switch for its reasoning: the lowest effort still thinks before it answers.

    So the whole reply is held to a single answer block, in the model's own markers. vLLM must run without
    `--reasoning-parser`, or it lets the model think first and only then holds it to anything.
    """

    calls_tools = False

    def _options(self, pattern: str | None, customer: str) -> dict:
        answer = (
            {"type": "regex", "pattern": pattern}
            if pattern
            else {"type": "any_text", "excludes": list(MARKERS.values())}
        )
        start, text, end = ({"type": "token", "token": token} for token in (TURN, ANSWER, END))
        reply = {"type": "sequence", "elements": [start, text, answer, end]}
        return {
            **super()._options(None, customer),
            "chat_template_kwargs": {"reasoning_effort": "none"},
            "structured_outputs": {"structural_tag": json.dumps({"type": "structural_tag", "format": reply})},
        }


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


def grammar(pattern: str) -> str:
    """Writes a pattern from `actions.pattern` in llama.cpp's own notation, which quotes plain text.

    Handles what those patterns use: plain text, `\\` escapes, `[...]`, `(?:...)`, `|` and `{m,n}`.
    """
    parts, text = [], ""
    for token in re.findall(r"\\.|\[(?:\\.|[^\]\\])*\]|\(\?:|\{\d+,\d+\}|.", pattern, re.DOTALL):
        if token in ("(?:", ")", "|") or re.fullmatch(r"\[.+\]|\{\d+,\d+\}", token, re.DOTALL):
            if text:
                parts.append(f'"{text}"')
                text = ""
            parts.append("(" if token == "(?:" else token)
        else:
            plain = token[-1]
            text += "\\" + plain if plain in '"\\' else plain
    if text:
        parts.append(f'"{text}"')
    return "root ::= " + " ".join(parts).replace("] {", "]{")
