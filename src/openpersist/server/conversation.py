"""A live session with frames, audio and text in, and text and the developer's own function calls out.

It knows no job. The developer says what the model
is for (`instructions`) and what it can do (`tools`), with OpenAI's Realtime names. Only
`input_image_buffer.append` is ours.

The model answers when someone stops speaking, or when the client sends `response.create`. Speaking, or
`response.cancel`, stops an answer that is being written. The model can also choose to keep watching. It is then asked again when the screen changes, or after a few seconds, until it says or does
something.

Each answer looks at the newest frame, next to those of earlier answers. Given two new frames at once, Gemma 4 E4B
and 12B pressed the wrong place, so movement between two answers goes unseen for now.

With `turn_detection.early_response_ms`, the model is also asked again and again while someone is still speaking, each
time with the sound so far. What it says then stays here, but its calls go out at once. See `_answer`.

What someone says is written down first, and the answer sees the recording and the words. Without transcription it
only has the recording, and starts sooner. A model that doesn't hear gets the words alone, from `engine.ears`.
"""

import asyncio
import base64
import binascii
import copy
import hashlib
import io
import json
import logging
import re
import time
import uuid
import wave
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass, field, replace
from itertools import zip_longest

import numpy as np
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from PIL import Image

from openpersist.server import older
from openpersist.server.ahead import Ahead, Start
from openpersist.server.audio import LEAD_MS, Ear
from openpersist.server.engine import (
    MAX_REPLY,
    WAIT,
    EngineError,
    Media,
    Piece,
    Reply,
    TooLong,
    TooMuch,
    Unavailable,
    Usage,
)
from openpersist.server.guess import Asked, Guess
from openpersist.server.metrics import metrics
from openpersist.server.reflex import Known, Likely, Reflexes, read
from openpersist.server.store import SavedSession
from openpersist.server.voice import RATE, VOICES, Aloud, Style
from openpersist.server.words import Following

log = logging.getLogger(__name__)

MAX_IMAGE_CHARS = 8_000_000
MAX_TEXT_CHARS = 20_000
ALIVE_EVERY = 1  # second
LANGUAGE = r"([A-Za-z]{2,3}(-[A-Za-z0-9]{2,4})?)?"  # such as en or pt-BR
NEXT_CALL = re.compile(r"\[TOOL_CALLS\]\w+\[ARGS\]")  # how Mistral's models begin a call
MAX_AUDIO_CHARS = 1_400_000  # in one event; about 20 seconds at 24 kHz
MAX_UNSENT_SECONDS = 300  # of audio waiting for input_audio_buffer.commit
TELL_AFTER = (
    20  # seconds that a model server is away before the client hears of it: Opensky hangs up at errors
)
TRY_AGAIN = 1  # second until a model server that is away is asked again; after TELL_AFTER up to 5
LOOK_AGAIN = 5  # seconds until a model that keeps watching is asked again, even if nothing changed
SELDOM = 60  # the most, if pictures come as messages; the time doubles until one does
WAIT_FOR_WORDS = 3  # seconds that an answer waits for a recording to be written down; usually it takes 0.3
WAIT_FOR_PICTURE = 1  # second after a result in which an answer waits for a picture that came later
WAIT_FOR_MORE = 0.3  # the same if one came while the call was still being carried out
LOOKS_ANEW = 2  # times that an answer begins again because a newer picture came
BY_ITSELF = 1  # second after which a picture in a message was not sent together with a request for an answer
MAX_CLIPS, KEEP_CLIPS = 6, 2  # recordings in the prompt before older ones are dropped, and how many then stay
STEPS = 3  # frames that stay while the model works on one request: the newest, and those it last acted on
MAX_ITEMS, KEEP_ITEMS = 60, 30  # the same for everything said and done

WAIT_TOOL = {
    "name": WAIT,
    "description": "Do and say nothing for now, and look again when the screen changes. "
    "Use this while you wait for something to appear, finish or change.",
    "parameters": {"type": "object", "properties": {}},
}
# After the sound so far. The tools before it stay the same, so that the model server still knows the prompt's start.
STILL_SPEAKING = (
    "(The user is still speaking, and more is coming. Act on what is already clear and not done yet. "
    f"Otherwise call {WAIT}.)"
)
FINISHED = (
    "(The user has finished speaking, and what they said is complete now. Do what is left of it. If nothing is left, "
    "answer them.)"
)
# After what the user asked for. Without it, each look seems to be the first, and asks the model to wait once more.
LOOKS_AGAIN = (
    "(You are already waiting, and this is the screen now. If what the user asked for can be done or answered now, "
    f"do it at once, without explaining. Otherwise call {WAIT}.)"
)
# With `shows_before`, a model that waits also sees the screen that it last waited at. With only the newest one, Inkling 2
# Small read 91 degrees, was to speak at 90, and could not tell whether it was getting warmer or colder.
BEFORE = "(The screen when you last looked:)"
NOW = "(The screen now:)"
# Freefall sends no picture while nothing changes. Gemma 4 12B clicked a file once, waited for it to open, and was never
# asked again.
# "What is still missing? Do that now" made it act where it had to wait.
STILL_THE_SAME = (
    "(You have waited {seconds} seconds, and nothing has changed on the screen. Compare the screen with what the user "
    "asked for. If it is done, say so. If you are waiting for something to appear, "
    f"call {WAIT}.)"
)
# For functions that are called once for each time that something is so. At each look the model says of all of them whether
# they are, and is not told what it said before. Offered one by one, next to keep_watching, Qwen3.5-9B called them hardly
# ever, and with its earlier calls in sight Gemma 4 12B repeated them. Those that take arguments still stand by themselves.
LOOK = "tell_what_is_so"
LOOK_TOOL = {
    "name": LOOK,
    "description": "Tell for each of these whether it is so in the newest picture. "
    "Call this whenever there is nothing else to do or say.",
}
REPORTS = (
    f"(This is the picture now. Call {LOOK} with what is so in it{{others}}. If the user asked for something else that "
    "can be done or answered now, do that. Don't explain.)"
)
GONE = 1  # second that something must not have been so before it counts as new
# When the app asks for an answer and nothing came since the last one. Without a user's turn at the end, llama.cpp goes on
# with the model's own sentence, and refuses a prompt that ends with two of them.
GO_ON = "(The app asks for an answer. Nothing is new since your last one.)"
NOTHING_NEW = f"{GO_ON[:-1]} You can act, answer or wait.)"
# With `duplex`, behind what came while the model was writing. Without it, small models begin their answer anew.
CUT = (
    "(This came while you were giving the answer above. The user already has all of that answer, and what you write now "
    "comes right after its last word.)"
)
# The same between two calls. When this only said that the work is not finished, Gemma 4 12B often went on with it and left
# the question for later.
WORKING = (
    "(This came while you were still working on what the user asked for before. You are asked again for the rest of that "
    "work once you have answered.)"
)
# When someone spoke while an answer was being said aloud, and the app stopped playing it. In front of their words: behind
# them, Gemma 4 E4B went on with its answer after "stop". It also did so when the hint repeated what was not spoken, and
# began anew after an "mm-hm".
UNHEARD = (
    "(You were speaking when the user said what follows. They had heard the answer above up to its last word, and the "
    "rest was not spoken.)"
)
JOINED = "joined"  # why an answer is stopped: there is something new, and it goes on with that
RECALLED = "recalled"  # why an answer is stopped: something was seen before, and is to be reported at once
MAX_EARLY_TEXT = 200  # letters after which a model that talks instead of calling something is not listened to
OPTIONS = (
    "instructions",
    "output_modalities",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "max_output_tokens",
    "temperature",
    "reasoning",
)
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")  # how much a model is asked to think
NOT_WRITTEN = "(The user said something here that could not be written down.)"
GOES_ON = "(The same recording goes on.)"
DELETED = "(The app deleted this result.)"
FULL = 0.75  # of what the model takes, before the older half is dropped; the rest is for what is new, and the answer
KEEP_WORDS = 10  # things the user said that stay when the turns around them are dropped
KEEP_LETTERS = 4_000  # in all of these together
OLD_FRAME = "(An older frame of the screen.)"
LEFT = "Unknown: the user said something new before this had a result."
RUNNING = "It is still running. You are told when it has ended."  # the same with `duplex`
# When it has answered that in words alone. Whether the work from before is finished is for the model to tell: the server
# doesn't know.
RESUMES = "(Your answer has reached the user, and they have said nothing since. You can act, answer or wait.)"
STILL = "(The user has said nothing since. You can act, answer or wait.)"  # when it ended without a word
# Models write the space with the word behind it, so there is none yet. "3." may become "3.5".
SENTENCE_ENDS = re.compile(r"(?<!\d)[.!?…:;][^\w\s]*$|[.!?…:;]\W*\s$|\n$|[。！？]$")
MAY_FINISH = 2.0  # seconds that something new waits for the end of a sentence, with `duplex`
MAY_END = 0.5  # seconds that something new waits for a call that is being carried out, with `duplex`
FORGOTTEN = {
    "input_audio": "(The user said something here. The recording is no longer kept.)",
    "image_url": "(The user sent a picture here. It is no longer kept.)",
}
TURNS = {
    "interrupt_response": True,
    "create_response": True,
}  # what speech does, unless the client says otherwise
EARLY = (
    "early_response_ms"  # ours: how much more has to be said before the model is asked again; None is never
)
KNOWN_TURNS = {"type", "threshold", "prefix_padding_ms", "silence_duration_ms", EARLY, *TURNS}


# Settings of OpenAI's that change how well something works, not what it does, and that its clients often send unasked.
# Many apps show every error to their user, so these are listed in `session.updated` instead.
SEMANTIC = "audio.input.turn_detection.type"
OPENAIS = {
    *(
        "include",
        "model",
        "prompt",
        "reasoning",
        "speed",
        "tracing",
        "truncation",
        "voice",
    ),
    "audio.input.noise_reduction",
    "audio.output.voice",
    *(
        f"audio.input.transcription.{name}"
        for name in ("delay", "keywords", "language", "languages", "prompt")
    ),
    *(f"audio.input.turn_detection.{name}" for name in ("eagerness", "idle_timeout_ms")),
    SEMANTIC,
}


class BadEvent(Exception):
    pass


class TooLate(BadEvent):
    """There was no answer left to cancel. Apps cancel whenever the user speaks, and tell this error by its code."""


class NotYet(EngineError):
    """The model found nothing to do while someone is still speaking."""


class Newer(Exception):
    """A newer picture came before the model had decided on the last one."""


class WrongCall(EngineError):
    """The model called a tool in a way that must not reach the developer."""


class Part(Media):
    """A part of what the user said, or a whole message, that remembers which item it came from."""

    item_id = ""
    name = ""  # of the function that a result is still to come from
    beside_result = False  # written right after the result of a call


class Frame(Part):
    """A frame of the live view, and not a picture that the user sent."""

    seen = 0.0  # when it came


@dataclass(frozen=True)
class Options:
    """How to answer: what the session says, unless one `response.create` says otherwise."""

    instructions: str = ""
    tools: dict[str, dict] = field(default_factory=dict)
    choice: str | dict = "auto"  # the client's tool_choice
    most: int | None = None  # tokens in one answer
    parallel: bool = True  # the client's parallel_tool_calls: whether one answer may have several calls
    temperature: float | None = None  # None leaves it at 0
    effort: str | None = None  # how much the model thinks; None is as little as it can
    metadata: dict | None = None
    screens: int | None = None  # how many of the last screens the model sees; None leaves it to us
    notes: bool = (
        True  # whether the model reads ours while it watches or listens, on when to act and when to wait
    )
    duplex: bool = False  # whether what is said joins the answer that is being given, instead of stopping it
    aloud: bool = False  # whether answers are spoken
    style: Style = field(default_factory=Style)

    def usable(self) -> tuple[list[dict], bool]:
        """The tools that the model may call now, and whether it must."""
        if self.choice == "none":
            return [], False
        if isinstance(self.choice, dict):
            return [self.tools[self.choice["name"]]], True
        return list(self.tools.values()), self.choice == "required" and bool(self.tools)


class Answer:
    """One answer while it is being given."""

    def __init__(self, options: Options, early: bool = False):
        self.id, self.item_id, self.options = _id("resp"), _id("item"), options
        self.early = early  # while someone is still speaking
        self.beside_work = False  # whether it is about something that was said between two calls
        self.outdated = False  # whether a result came after it was asked for, and before it wrote anything
        self.resumes = ""  # what it is told, if it is there to go on with those
        self.sentence_over = asyncio.Event()  # whether its text ends with a whole sentence so far
        self.cut = False  # whether something new came while it was being written, and it goes on with that
        self.again = False  # whether the model chose to wait, and only the screen is new
        self.still = 0  # seconds that not even that has changed
        self.unchanged = False  # whether the screen that an app sends shows the same as before the last step
        self.unpictured = False  # whether that is only because no picture came since
        self.told = False  # whether the client knows of it
        self.said, self.frames = 0, []  # how much of what the user said it was given, and the newest frame
        self.text, self.calls, self.output = "", [], []
        self.text_at, self._places = 0, 0
        self.call_ids: list[str] = []
        self.reply_id = ""  # what the history calls it once a call was released
        self.begun: dict[str, dict] = {}  # the calls that the client saw begin, by their ids
        self.released: list[dict] = []  # those it was given before the answer has ended, for good
        self.usage: Usage | None = None
        self.asked = False  # whether the model has been given what there is
        self.known: Known | None = None  # what is so, if that is known without the model
        self.check: Likely | None = None  # what was acted on already, and the model is asked about now
        self.so: dict[str, bool] | None = None  # what the model said is so

    def place(self) -> int:
        """Where the next item stands in the output."""
        self._places += 1
        return self._places - 1

    def call_id(self, i: int) -> str:
        """The same for a call from its first part on."""
        while len(self.call_ids) <= i:
            self.call_ids.append(_id("call"))
        return self.call_ids[i]

    def at(self, index: int) -> dict:
        return {"response_id": self.id, "output_index": index}

    def end(self, model: str, status: str, details: dict | None = None) -> dict:
        """Counts the answer, and describes it."""
        metrics.add("openpersist_answers_total", model=model, status=status)
        if self.usage:
            for kind in ("input", "cached", "output"):
                metrics.add("openpersist_tokens_total", getattr(self.usage, kind), model=model, kind=kind)
        return self.describe(status, details)

    def describe(self, status: str, details: dict | None = None) -> dict:
        usage = None
        if self.usage:
            usage = {
                "input_tokens": self.usage.input,
                # The model servers only give totals, so pictures and sound are counted as text.
                "input_token_details": {
                    "text_tokens": self.usage.input,
                    "audio_tokens": 0,
                    "image_tokens": 0,
                    "cached_tokens": self.usage.cached,
                    "cached_tokens_details": {
                        "text_tokens": self.usage.cached,
                        "audio_tokens": 0,
                        "image_tokens": 0,
                    },
                },
                "output_tokens": self.usage.output,
                "output_token_details": {"text_tokens": self.usage.output, "audio_tokens": 0},
                "total_tokens": self.usage.input + self.usage.output,
            }
        return {
            "id": self.id,
            "object": "realtime.response",
            "status": status,
            "status_details": details,
            "output": self.output,
            "output_modalities": ["audio" if self.options.aloud else "text"],
            "max_output_tokens": self.options.most or "inf",
            "metadata": self.options.metadata,
            "usage": usage,
            "screen_unchanged": self.unchanged,
        }


class Ready:
    """Finds the calls of an answer that are complete while the model is still writing.

    In their order, and from the first doubt on none at all: they then wait for the end of the answer, as something may
    still change there. A call that says the same as an earlier one is such a doubt, because some models write the same
    call until they are cut off, and only the first one counts then.
    """

    def __init__(self, several: bool):
        self._most = float("inf") if several else 1
        self._written: dict[int, dict] = {}
        self._next = 0
        self._given: list[tuple[str, dict]] = []

    def gave(self, i: int) -> bool:
        return i < self._next

    def stop(self) -> None:
        self._most = 0

    def after(self, piece: Piece) -> Iterable[tuple[int, dict]]:
        call = self._written.setdefault(piece.call, {"name": piece.name, "arguments": ""})
        if not self.gave(piece.call):
            call["arguments"] += piece.arguments
        if "}" not in piece.arguments and piece.call <= self._next:
            return
        while self._next < self._most and (call := self._written.get(self._next)):
            try:
                arguments = json.loads(call["arguments"])
            except ValueError:
                return
            # Nothing at all may be a start that a server sends before it knows more.
            if not isinstance(arguments, dict) or not arguments and piece.call == self._next:
                return
            if (call["name"], arguments) in self._given:
                return self.stop()
            self._given.append((call["name"], arguments))
            self._next += 1
            yield self._next - 1, call


class Conversation:
    shows_before = False  # being tried, see BEFORE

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
        self.options = Options()
        self.shows_life = False  # whether the client is shown every second that the connection works
        self.older_names = False  # whether the client knows events by the names of OpenAI's first version
        self.used = Usage()  # tokens that are not counted for the customer yet
        self._ear, self._turns = Ear(), TURNS
        self._speech: str | None = None  # the id that what is being said will have as an item
        self._growing: list[
            Part
        ] = []  # the recording of what is being said, once an early answer may need it
        self._more = False  # whether enough was said for another early answer
        self._resumes = (
            ""  # what the next answer is told, to go on with the work beside which the last one came
        )
        self._resumed = False  # whether it went on, and may stop once more before the work is done
        self._postponed = (
            False  # whether the client asked for an answer, which comes after what is being said
        )
        self._finished = False  # whether what an early answer acted on is complete now, and not answered yet
        self._last_words = ""  # that an early answer was given
        self._ears = engine.ears or engine  # what turns recordings into words
        self._writes_down = True  # whether it does; always, if the model itself doesn't hear
        self._language = ""  # that is spoken; without it, what writes down finds out by itself
        self._unwritten: asyncio.Queue[tuple[str, list[Part], Following | None]] = asyncio.Queue()
        self._following: Following | None = (
            None  # what writes speech down while it is being spoken, if it can
        )
        self._heard: dict[str, str] = {}  # what was said in a recording, by item id
        self._saving = asyncio.Lock()  # so that things are saved in the order in which they happened
        self._now: Answer | None = None  # the answer that is being given
        self._joining: asyncio.Task | None = None  # waits until what is new is written down and can join that
        self._news_at: float | None = None  # when something was said while a call was being carried out
        self._writing: asyncio.Task | None = None  # the model writing an answer
        self._stopped = ""  # why that was stopped
        self._starting = False  # the client is being told of an answer that the model is about to write
        self._aloud = Aloud(engine.voice, self._send) if engine.voice else None
        self._saying = False  # whether an answer is complete, and still being said
        self._paused: tuple[str | None, float] | None = None  # what the client stopped playing, and where
        self._counted = False  # whether what was said last had words
        self._cut_due = False  # whether it was for words, so that the rest won't be heard
        self._unheard = False  # whether there is such a rest, until the model was told
        self._taking_in: set[asyncio.Task] = set()  # things said that are being written down, with `duplex`
        self._once: Options | None = None  # for the next answer only
        self._history: list[
            dict
        ] = []  # messages, oldest first; a user's content is a list that `_trim` may change
        self._last = Usage()  # what the last prompt and its answer took
        self._earlier: list[Part] = []  # the user's words from turns that are no longer in the history
        self._said: list[dict] = []  # what the user said and typed that is not answered yet
        self._items: dict[str, dict] = {}  # everything said and done, by id, as clients are told about it
        self._frame: dict | None = None  # the newest frame, unless an answer has already been given on it
        self._shown = ""  # the last frame we were sent
        self._calls: dict[str, dict] = {}  # calls whose result we are waiting for
        self._left: dict[
            str, dict
        ] = {}  # what stands for the results of calls that the client was talked out of
        self._live = False  # whether the client shows a screen, also as messages with only a picture
        self._result_at: float | None = None  # when the last result came, until a picture comes after it
        self._pictured = asyncio.Event()
        self._due = False  # whether an answer is wanted
        self._covered = False  # whether what that one is about is in the answer before it
        self._watching = False  # whether the model wants to look again when the screen changes
        self._patience = LOOK_AGAIN  # seconds until it is asked again although no picture came as a message
        self._leaving: list[str] = []  # deleted pictures that the next answer still sees
        self._waits_for: list[Part] = []  # what the user had said when it chose that
        self._waited_on: Frame | None = None  # the screen it saw when it last chose that
        self._pictures: set[str] = set()  # the messages with a picture, as which many apps send their screen
        self._meanwhile: set[str] = set()  # those of them that came before the results of the last calls
        self._newer = False  # whether one came since the model was last asked
        self._asked = False  # whether the client asked for the next answer
        self._shown_at: float | None = None  # when such a message came that no answer was asked for yet
        self._streams = False  # whether they also come by themselves, so that a model can wait for one
        self._so: dict[str, float | None] = {}  # what was reported, and since when it is no longer so
        self._reports: dict[str, dict] = {}  # calls that report something, until their result comes
        self._changed = asyncio.Event()
        self._reflexes = Reflexes() if engine.reflexes else None
        self._framed = asyncio.Event()  # whether there is a frame that they have not seen
        self._recalled: tuple[dict, Known] | None = None  # the frame that they know, until that is dealt with
        self._check: tuple[dict, Likely] | None = None  # what was acted on, until the model has looked too
        self._guess: Guess | None = None  # the answer that began in the pause that there is now
        self._ahead = Ahead(engine, customer, self.id, self._next_start) if engine.ahead else None

    async def run(self) -> None:
        self._restore(await self.saved.events())
        await self._send("session.created", session=self._describe())
        answering = asyncio.create_task(self._answer_forever())
        receiving = asyncio.create_task(self._receive_forever())
        tasks = {answering, receiving, asyncio.create_task(self._write_down_forever())}
        if self.shows_life:
            tasks.add(asyncio.create_task(self._show_life()))
        if self._ahead:
            tasks.add(asyncio.create_task(self._ahead.run()))
        if self._reflexes:
            tasks.add(asyncio.create_task(self._recall_forever()))
        if self._aloud:
            tasks.add(asyncio.create_task(self._aloud.run()))
        try:
            finished, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in finished:
                task.result()
        finally:
            self._drop_guess()
            if self._joining:
                tasks.add(self._joining)
            tasks |= self._taking_in
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.saved.end()

    async def _send(self, type: str, **fields) -> None:
        if self.older_names:
            if (then := older.event(type, fields)) is None:
                return
            type, fields = then
        await self.socket.send(json.dumps({"type": type, "event_id": _id("event"), **fields}))

    async def _show_life(self) -> None:
        """A client whose network has changed is told by nobody that its connection is dead."""
        while True:
            if not self.socket.transport.get_write_buffer_size():  # else something is on its way already
                await self.socket.send('{"type": "session.alive"}')
            await asyncio.sleep(ALIVE_EVERY)

    async def _save(self, kind: str, data: dict) -> None:
        async with self._saving:
            await self.saved.add(kind, data)

    async def _send_error(
        self, type: str, message: str, event_id: str | None = None, code: str | None = None
    ) -> None:
        await self._send(
            "error", error={"type": type, "code": code, "message": message, "event_id": event_id}
        )

    def _describe(self) -> dict:
        silence = self._ear.silence_ms
        turns = None
        if silence is not None:
            turns = {
                "type": "server_vad",
                "threshold": self._ear.threshold,
                "prefix_padding_ms": self._ear.lead_ms,
                "silence_duration_ms": silence,
                **self._turns,
            }
        listening = {
            "format": {"type": "audio/pcm", "rate": self._ear.rate},
            "turn_detection": turns,
            "transcription": self._transcription() if self._writes_down else None,
        }
        speaking = {
            "format": {"type": "audio/pcm", "rate": RATE},
            "voice": self.options.style.voice,
            "speed": self.options.style.speed,
        }
        return {
            "id": self.id,
            "type": "realtime",
            "model": self.model,
            "instructions": self.options.instructions,
            "tools": [{"type": "function", **tool} for tool in self.options.tools.values()],
            "tool_choice": self.options.choice,
            "parallel_tool_calls": self.options.parallel,
            "max_output_tokens": self.options.most or "inf",
            "temperature": self.options.temperature or 0,
            "reasoning": {"effort": self.options.effort} if self.options.effort else None,
            "screens": self.options.screens,
            "notes": self.options.notes,
            "duplex": self.options.duplex,
            "takes_bare_pictures": True,
            "input_modalities": ["text", "image"] + ["audio"] * bool(self.engine.hears or self.engine.ears),
            "output_modalities": ["audio" if self.options.aloud else "text"],
            "audio": {"input": listening} | ({"output": speaking} if self._aloud else {}),
            "unconfirmed_calls": [*self._calls.values(), *self._reports.values()],
            "last_item_id": self._last_item(),
        }

    # Saving, and picking up a saved session. Frames and recordings are never saved.

    def _restore(self, events: list[tuple[str, dict]]) -> None:
        self._heard = {data["id"]: data["text"] for kind, data in events if kind == "heard"}
        for kind, data in events:
            match kind:
                case "settings":
                    tools = {tool["name"]: tool for tool in data["tools"]}
                    choice, most = data.get("tool_choice", "auto"), data.get("max_output_tokens")
                    parallel = data.get("parallel_tool_calls", True)
                    asked = {name: data.get(name) for name in ("temperature", "effort", "screens")}
                    asked |= {"notes": data.get("notes", True), "duplex": data.get("duplex", False)}
                    if self._aloud and "voice" in data:
                        asked |= {"aloud": data["aloud"], "style": Style(data["voice"], data["speed"])}
                    self.options = Options(data["instructions"], tools, choice, most, parallel, **asked)
                    self._ear, self._turns = _listening(data["listening"], self._ear, self._turns, [])
                    self._writes_down = data["listening"]["transcription"] is not None
                    self._language = (data["listening"]["transcription"] or {}).get("language", "")
                case "said":
                    id, texts = data["id"], data["texts"]
                    if heard := self._heard.get(id):  # as many parts as before, because replies count them
                        texts = [heard] + [GOES_ON] * (len(texts) - 1)
                    self._said += [_words(text, id) for text in texts]
                    self._items[id] = (data.get("item") or _user_item(id, _typed(texts))) | {
                        "status": "completed"  # it was still being said when an early answer began
                    }
                    if heard:
                        self._items[id]["content"] = [{"type": "input_audio", "transcript": heard}]
                case "loaded":
                    self._add_loaded(data["id"], data["text"])
                case "reply":
                    self._add_said(data["said"], [])
                    aloud = data.get("aloud", False)
                    self._add_reply(data.get("id") or _id("item"), data["text"], data["calls"], aloud=aloud)
                case "call":
                    self._add_call(data["reply"], data["call"])
                case "more_text":
                    aloud = data.get("aloud", False)
                    self._add_more_text(data["reply"], data["id"], data["text"], "completed", aloud)
                case "report":
                    self._add_report(data)
                case "result":
                    in_time = data.get("in_time", False)
                    self._add_result(data.get("id") or _id("item"), data["call_id"], data["output"], in_time)
                case "cut":
                    if data["id"] in self._items:
                        self._shorten(data["id"], data["text"])
                case "left":
                    self._leave_calls(data.get("running", False))
                case "deleted":
                    self._remove(data["id"], data.get("was_screen", False))

    async def _say(self, item: dict, parts: list[Part]) -> None:
        """Saved at once, so that nothing that was confirmed is lost, even if no answer has come yet."""
        for part in parts:
            part.item_id = item["id"]
        texts = [part.get("text") or FORGOTTEN[part["type"]] for part in parts]
        await self._save("said", {"id": item["id"], "texts": texts, "item": item})
        self._said += parts
        self._items[item["id"]] = item

    def _add_loaded(self, id: str, text: str) -> None:
        """Something that the assistant said before this session, and after everything the user has said so far."""
        self._add_said(len(self._said), [])
        if self._now:
            self._now.said = 0
        self._history.append(_whole(id, role="assistant", content=text))
        self._items[id] = _message(id, "completed", text)

    def _add_said(self, count: int, frames: list[dict]) -> None:
        """Moves what an answer has dealt with into the history."""
        parts = self._said[:count]
        del self._said[:count]
        self._history, parts = self._in_order(parts)
        self._meanwhile.clear()
        if self._history and self._history[-1]["role"] == "tool":
            for part in parts:  # what an app writes beside each result, unless somebody typed just then
                part.beside_result = part["type"] == "text" and part.item_id not in self._heard
        if parts or frames:
            self._history.append(_whole("", role="user", content=frames + parts))

    def _in_order(self, said: list[Part]) -> tuple[list[dict], list[Part]]:
        """The history and what was said since, with pictures from during the last calls in front of those calls.
        Behind the results, a menu that the calls had opened and used looked as if it was open now, and Gemma 4 12B
        clicked in it once more. Leaving it out made it start again. The only picture there is stays where it is."""
        early = [part for part in said if part.item_id in self._meanwhile]
        later = any(part.item_id in self._pictures - self._meanwhile for part in said)
        from_the_end = range(len(self._history) - 1, -1, -1)
        calls = next((i for i in from_the_end if self._history[i]["role"] != "tool"), 0)
        if not (early and later and self._history[calls].get("tool_calls")):
            return self._history, said
        before, after = self._history[:calls], self._history[calls:]
        if before and before[-1]["role"] == "user":
            early = before.pop()["content"] + early
        shown = _whole("", role="user", content=early)
        return [*before, shown, *after], [part for part in said if part.item_id not in self._meanwhile]

    def _add_reply(
        self, id: str, text: str, calls: list[dict], status: str = "completed", aloud: bool = False
    ) -> None:
        message = _whole(id, role="assistant", content=text)
        if text:
            self._items[id] = _message(id, status, text, aloud)
        for call in calls:
            item = _call_item(call)
            self._items[item["id"]] = item
        if calls:
            message["tool_calls"] = [_told_to_model(call) for call in calls]
        self._history.append(message)
        self._calls = {call["call_id"]: call for call in calls}

    def _add_call(self, reply: str, call: dict) -> None:
        """One more call of an answer that is in the history already, perhaps with results of its earlier calls."""
        message = next((m for m in reversed(self._history) if m.item_id == reply), None)
        if message is None:  # the client has deleted all of it
            self._history.append(message := _whole(reply, role="assistant", content=""))
        message.setdefault("tool_calls", []).append(_told_to_model(call))
        item = _call_item(call)
        self._items[item["id"]] = item
        self._calls[call["call_id"]] = call
        # What the client has shown since the first call is from before this one.
        self._meanwhile |= {part.item_id for part in self._said} & self._pictures

    def _add_more_text(self, reply: str, id: str, text: str, status: str, aloud: bool) -> None:
        """What the model said behind its calls. It goes in front of them, because only results may follow a call."""
        places = (i for i, m in enumerate(self._history) if m.item_id == reply)
        self._history.insert(next(places, len(self._history)), _whole(id, role="assistant", content=text))
        self._items[id] = _message(id, status, text, aloud)

    def _add_report(self, call: dict) -> None:
        """The model isn't shown it, so that it judges each picture by itself."""
        item = _call_item(call)
        self._items[item["id"]] = item
        self._reports[call["call_id"]] = call

    def _is_in_time(self, call_id: str) -> bool:
        """Whether the model has done nothing yet since it was told that this call still runs. Its result then stands
        where it belongs, in front of what was said meanwhile. Behind those words, Qwen4 35B went on with the failed call
        and passed over what it was asked for."""
        begun = self._now and (self._now.text or self._now.calls or self._now.released)
        left = self._left.get(call_id)
        if begun or left is None or left["content"] != RUNNING:
            return False
        for message in reversed(self._history):
            if message is left or message["role"] != "tool":
                return message is left
        return False

    def _add_result(self, id: str, call_id: str, output: str, in_time: bool = False) -> None:
        if self._reports.pop(call_id, None):
            self._items[id] = _result_item(id, call_id, output)
            return
        if message := self._left.pop(call_id, None):  # it comes after all
            if message["content"] == RUNNING and not in_time:  # the model was told so, and has gone on since
                text = f"(From the app, not from the user:)\n{message.name} has ended, and this came of it:\n{output}"
                self._said.append(_words(text))
            else:
                message["content"] = output
            self._items[id] = _result_item(id, call_id, output)
            return
        self._history.append(_whole(id, role="tool", tool_call_id=call_id, content=output))
        self._items[id] = _result_item(id, call_id, output)
        del self._calls[call_id]

    def _leave_calls(self, running: bool = False) -> None:
        """Goes on without the results that are still missing."""
        for call_id, call in self._calls.items():
            content = RUNNING if running else LEFT
            self._left[call_id] = _whole("", role="tool", tool_call_id=call_id, content=content)
            self._left[call_id].name = call["name"]
            self._history.append(self._left[call_id])
        self._calls = {}

    def _remove(self, id: str, was_screen: bool = False) -> None:
        """Takes an item out of everything the model is shown. A picture of the screen leaves a word in its place."""
        item = self._items.pop(id)
        if item["type"] == "function_call_output":  # its call stays, and can't stand alone
            for message in self._history:
                if message.item_id == id:
                    message["content"] = DELETED
        elif item["type"] == "function_call":
            call_id = item["call_id"]
            for message in self._history:
                if calls := message.get("tool_calls"):
                    calls[:] = [call for call in calls if call["id"] != call_id]
                    if not calls:
                        del message["tool_calls"]
            self._history = [m for m in self._history if m.get("tool_call_id") != call_id]
            self._items = {i: item for i, item in self._items.items() if item.get("call_id") != call_id}
            self._reports.pop(call_id, None)
            self._left.pop(call_id, None)
            if self._calls.pop(call_id, None):
                self._changed.set()  # an answer may have been waiting for it
        elif item["role"] == "assistant":
            for message in self._history:
                if message.item_id == id:
                    message["content"] = ""
        else:
            self._take_out(id, [_words(OLD_FRAME, id)] if was_screen else [])
        self._history = [
            m for m in self._history if m["content"] or m.get("tool_calls") or m["role"] == "tool"
        ]

    def _shorten(self, id: str, text: str) -> None:
        """Leaves only this of an answer: what was heard."""
        self._items[id] |= {"status": "incomplete"}
        self._items[id]["content"] = [{"type": "output_audio", "transcript": text}]
        for message in self._history:
            if message.item_id == id and message["role"] == "assistant":
                message["content"] = text
        self._history = [
            m for m in self._history if m["content"] or m["role"] != "assistant" or m.get("tool_calls")
        ]

    def _take_out(self, id: str, left: list[Part]) -> None:
        """Puts these in the place of what the user said or showed."""
        if self._now and (gone := sum(part.item_id == id for part in self._said[: self._now.said])):
            self._now.said += len(left) - gone
        for parts in (
            self._said,
            self._waits_for,
            self._earlier,
            *(m["content"] for m in self._history if m["role"] == "user"),
        ):
            if place := [i for i, part in enumerate(parts) if part.item_id == id]:
                parts[place[0] : place[-1] + 1] = left

    def _let_go(self) -> None:
        """Older pictures of the screen that were deleted while an answer was about to look at them."""
        while self._leaving:
            id = self._leaving.pop()
            self._take_out(id, [_words(OLD_FRAME, id)])

    # Receiving

    async def _receive_forever(self) -> None:
        async for message in self.socket:
            event = {}
            try:
                try:
                    event = _bare_picture(message) or json.loads(message)
                except ValueError as e:
                    raise BadEvent("an event must be JSON text") from e
                if not isinstance(event, dict):
                    event = {}
                    raise BadEvent("an event must be a JSON object")
                await self._receive(event)
                if self._ahead and event.get("type") != "input_audio_buffer.append":
                    self._ahead.look()
            except TooLate as e:
                code = "response_cancel_not_active"
                await self._send_error("invalid_request_error", str(e), event.get("event_id"), code)
            except BadEvent as e:
                await self._send_error("invalid_request_error", str(e), event.get("event_id"))

    async def _receive(self, event: dict) -> None:
        match event.get("type"):
            case "session.update":
                await self._configure(older.settings(_dict(event.get("session"), "session")))
            case "input_image_buffer.append":
                self._see(event.get("image"))
                self._live = True
                self._show_result()
                if id := event.get("event_id"):  # so that a client on a slow line knows when to send the next
                    await self._send("input_image_buffer.appended", client_event_id=id)
            case "input_audio_buffer.append":
                await self._hear(event.get("audio"))
            case "input_audio_buffer.commit":
                if not self._ear.seconds:
                    raise BadEvent("there is no audio to commit")
                await self._commit()
            case "input_audio_buffer.clear":
                await self._drop_speech()
                self._ear.clear()
                self._following = None
                await self._send("input_audio_buffer.cleared")
                await self._play_on()
            case "conversation.item.create":
                await self._add_item(_dict(event.get("item"), "item"), event.get("previous_item_id"))
            case "conversation.item.retrieve":
                await self._send("conversation.item.retrieved", item=self._items[self._known(event)])
            case "conversation.item.delete":
                id = self._known(event)
                # Freefall deletes its old screens as soon as it has sent a new one. Without a trace of them, Gemma 4 12B
                # did a finished search again.
                was_screen = bool(self._live and self.options.tools and id in self._pictures)
                if was_screen and (self._due or self._now and not self._now.asked):
                    # It does so right after each new one. Whether the next answer still sees them must not depend on what
                    # comes first: without them, Gemma 4 12B chose the same entry of a menu again and again.
                    self._leaving.append(id)
                    del self._items[id]
                else:
                    self._remove(id, was_screen)
                await self._save("deleted", {"id": id, "was_screen": was_screen})
                await self._send("conversation.item.deleted", item_id=id)
            case "conversation.item.truncate":
                await self._truncate(event)
            case "output_audio_buffer.paused":
                await self._pause(event)
            case "response.create":
                if "frame_after" in event:  # the client took care that the model gets a fresh look
                    self._show_result()
                await self._ask(event.get("response"))
            case "response.cancel":
                if not self._stop("client_cancelled") and not await self._drop_asked("client_cancelled"):
                    raise TooLate("there is no answer to cancel")
            case other:
                raise BadEvent(f"unsupported event type: {str(other)[:80]}")

    async def _configure(self, session: dict) -> None:
        """Checks everything before it changes anything. What we don't have is named, and the rest still applies."""
        ignored = _unknown(session, "", {"type", "model", *OPTIONS, "audio", "screens", "notes", "duplex"})
        if session.get("model", self.model) != self.model:
            ignored.append("model")
        options = self._changed_options(session, ignored)
        if "screens" in session:
            screens = session["screens"]
            if screens is not None and (type(screens) is not int or screens < 1):
                raise BadEvent("screens must be a whole number from 1, or null")
            options = replace(options, screens=screens)
        for name in ("notes", "duplex"):
            if name in session:
                if type(session[name]) is not bool:
                    raise BadEvent(f"{name} must be true or false")
                options = replace(options, **{name: session[name]})
        ear, turns, writes_down, language = self._ear, self._turns, self._writes_down, self._language
        audio = _dict(session.get("audio") or {}, "audio")
        if audio.get("input"):
            listening = _dict(audio["input"], "audio.input")
            ignored += _unknown(listening, "audio.input.", {"format", "turn_detection", "transcription"})
            ear, turns = _listening(listening, ear, turns, ignored)
            writes_down = listening.get("transcription", writes_down) not in (None, False)
            if not self.engine.hears and not writes_down:
                writes_down = True
                ignored.append("audio.input.transcription, because this model only gets the words")
            if isinstance(listening.get("transcription"), dict):
                about = listening["transcription"]
                known = {"model", "language"} if self._ears.follow else {"model"}
                ignored += _unknown(about, "audio.input.transcription.", known)
                language = about.get("language") or "" if self._ears.follow else ""
                if not isinstance(language, str) or not re.fullmatch(LANGUAGE, language):
                    raise BadEvent('transcription.language must be like "en" or "pt-BR"')
        if ear is not self._ear:
            await self._drop_speech()
            self._following = None
        self.options = options
        self._ear, self._turns, self._writes_down, self._language = ear, turns, writes_down, language
        described = self._describe()
        settings = {
            "instructions": options.instructions,
            "tools": list(options.tools.values()),
            "tool_choice": options.choice,
            "parallel_tool_calls": options.parallel,
            "max_output_tokens": options.most,
            "temperature": options.temperature,
            "effort": options.effort,
            "screens": options.screens,
            "notes": options.notes,
            "duplex": options.duplex,
            "aloud": options.aloud,
            "voice": options.style.voice,
            "speed": options.style.speed,
        }
        await self._save("settings", settings | {"listening": described["audio"]["input"]})
        known = [name for name in ignored if name.split(",")[0] in OPENAIS]
        await self._send("session.updated", session=described | {"not_supported": known})
        await self._name([name for name in ignored if name not in known])

    def _transcription(self) -> dict:
        return {"model": self._ears.model} | ({"language": self._language} if self._language else {})

    async def _name(self, ignored: list[str]) -> None:
        """Nothing that was asked for may be left out without a word."""
        if ignored:
            message = f"not supported here, and ignored: {', '.join(ignored)}"
            await self._send_error("invalid_request_error", message)

    def _changed_options(self, asked: dict, ignored: list[str]) -> Options:
        """The session's options with what is asked for, by the names that a session and a response share."""
        now = self.options
        instructions = asked.get("instructions", now.instructions)
        if not isinstance(instructions, str) or len(instructions) > MAX_TEXT_CHARS:
            raise BadEvent(f"instructions must be text of at most {MAX_TEXT_CHARS} characters")
        speak = asked.get("output_modalities") or ["audio" if now.aloud else "text"]
        if not isinstance(speak, list) or not all(kind in ("text", "audio") for kind in speak):
            raise BadEvent('output_modalities must be ["text"] or ["audio"]')
        aloud = (
            "audio" in speak and self._aloud is not None
        )  # without a voice it answers in text, and says so
        style = self._changed_style(asked, now.style, ignored) if self._aloud else now.style
        tools = now.tools
        if asked.get("tools") is not None:
            if not isinstance(asked["tools"], list):
                raise BadEvent("tools must be a list")
            others = [
                t for t in asked["tools"] if isinstance(t, dict) and t.get("type") not in (None, "function")
            ]
            ignored += [f"a tool of type {str(t['type'])[:80]}" for t in others]
            tools = {tool["name"]: tool for tool in (_tool(t) for t in asked["tools"] if t not in others)}
            if tools and not self.engine.calls_tools:
                raise BadEvent(f"{self.model} can't call tools")
        choice, most, parallel = now.choice, now.most, now.parallel
        if isinstance(choice, dict) and choice["name"] not in tools:
            choice = "auto"
        if asked.get("tool_choice") is not None:
            choice = _choice(asked["tool_choice"], tools)
        if asked.get("max_output_tokens") is not None:
            most = asked["max_output_tokens"]
            if most == "inf":
                most = None
            elif type(most) is not int or not 1 <= most <= 4096:
                raise BadEvent('max_output_tokens must be 1 to 4096, or "inf"')
        if asked.get("parallel_tool_calls") is not None:
            parallel = asked["parallel_tool_calls"]
            if not isinstance(parallel, bool):
                raise BadEvent("parallel_tool_calls must be true or false")
        temperature, effort = now.temperature, now.effort
        if "temperature" in asked:
            temperature = asked["temperature"]
            if temperature is not None and (
                type(temperature) not in (int, float) or not 0 <= temperature <= 2
            ):
                raise BadEvent("temperature must be 0 to 2, or null")
        if "reasoning" in asked:
            effort = _dict(asked["reasoning"] or {}, "reasoning").get("effort")
            if effort not in (None, *EFFORTS):
                raise BadEvent(f"reasoning.effort must be one of {', '.join(EFFORTS)}")
            if effort and not self.engine.takes_effort:
                effort = None
                ignored.append("reasoning")
        kept = {
            "screens": now.screens,
            "notes": now.notes,
            "duplex": now.duplex,
            "aloud": aloud,
            "style": style,
        }
        return Options(instructions, tools, choice, most, parallel, temperature, effort, **kept)

    def _changed_style(self, asked: dict, now: Style, ignored: list[str]) -> Style:
        about = _dict(_dict(asked.get("audio") or {}, "audio").get("output") or {}, "audio.output")
        ignored += _unknown(about, "audio.output.", {"format", "voice", "speed"})
        form = about.get("format")
        if form is not None and form not in ({"type": "audio/pcm"}, {"type": "audio/pcm", "rate": RATE}):
            raise BadEvent(f"audio.output.format must be audio/pcm at a rate of {RATE}")
        voice, speed = about.get("voice") or now.voice, about.get("speed") or now.speed
        if voice not in VOICES:  # such as those of OpenAI, which apps name without being asked
            ignored.append("audio.output.voice")
            voice = now.voice
        if type(speed) not in (int, float) or not 0.25 <= speed <= 2:
            raise BadEvent("audio.output.speed must be 0.25 to 2")
        return Style(voice, speed)

    def _see(self, image) -> None:
        frame = Frame(_image(image))
        if image == self._shown:
            return
        frame.seen = time.monotonic()
        self._shown, self._frame = image, frame
        self.engine.get_ready(frame, self.id, frame=True)
        if self._reflexes and self._shows_what_is_so():
            self._framed.set()
        elif self._watching:
            self._want_answer()

    async def _hear(self, audio) -> None:
        if not self.engine.hears and not self.engine.ears:
            raise BadEvent(f"{self.model} takes no audio")
        if not isinstance(audio, str) or len(audio) > MAX_AUDIO_CHARS:
            raise BadEvent(f"audio must be base64 text of at most {MAX_AUDIO_CHARS} characters")
        try:
            pcm = base64.b64decode(audio, validate=True)
        except binascii.Error as e:
            raise BadEvent("audio must be base64 text") from e
        if len(pcm) % 2:
            raise BadEvent("audio must be 16-bit samples")
        if self._ear.silence_ms is None and self._ear.seconds > MAX_UNSENT_SECONDS:
            raise BadEvent("too much audio without a commit")
        for what in self._ear.hear(pcm):
            if what == "started" or self._speech is None:
                self._speech = _id("item")
            when = (
                {"audio_start_ms": self._ear.since_ms}
                if what == "started"
                else {"audio_end_ms": self._ear.heard_ms}
            )
            await self._send(f"input_audio_buffer.speech_{what}", item_id=self._speech, **when)
            if what == "started":
                self._notice_streams()
            if what == "started" and self._turns["interrupt_response"] and not self.options.duplex:
                self._stop("turn_detected")
            if what == "stopped":
                id = await self._commit()
                if self.options.duplex:
                    task = asyncio.create_task(self._take_in(id), name="take in")
                    self._taking_in.add(task)
                    task.add_done_callback(self._taking_in.discard)
                elif self._turns["create_response"]:
                    self._want_answer()
        if self._ear.speaking or self._ear.silence_ms is None:
            self._follow()
            self._guess_the_end()
        early = self._turns.get(EARLY)
        if early and self.options.tools and self.options.choice == "auto" and self._ear.new_ms >= early:
            if not self._growing:
                await self._begin_speech()
            self._more = True
            self._changed.set()

    async def _take_in(self, id: str) -> None:
        """With `duplex`, what was said counts once it is in words. A cough has none, and changes nothing."""
        with suppress(TimeoutError):
            await asyncio.wait_for(self._unwritten.join(), WAIT_FOR_WORDS if self.engine.hears else None)
        self._counted = id in self._items
        if not self._counted:
            return
        if self._aloud:
            self._aloud.interrupted()
        if self._paused:
            self._cut_due = True
            self._aloud.stop()
        if self._turns["create_response"]:
            self._want_answer()
            self._join()
        elif self._paused:
            await self._cut_aloud()

    # Speaking

    async def _pause(self, event: dict) -> None:
        """The client stopped playing because someone speaks. Whether for good, only their words can tell."""
        if not (self.options.duplex and self._aloud):
            raise BadEvent("output_audio_buffer.paused needs a session with duplex, and a voice")
        id, ms = event.get("item_id"), event.get("audio_end_ms", 0)
        if type(ms) not in (int, float) or ms < 0:
            raise BadEvent("audio_end_ms must be a number from 0")
        last = self._aloud.last()
        if id is None or not self._aloud.knows(id):  # nothing was playing: all that it got was heard
            self._paused = last
        else:
            self._paused = id, ms
        if not (self._ear.speaking or self._taking_in):  # it took so long to get here
            await (self._cut_aloud() if self._counted else self._play_on())

    async def _play_on(self) -> None:
        if self._paused:
            self._paused, self._cut_due = None, False
            await self._send("output_audio_buffer.resume")

    async def _cut_aloud(self) -> None:
        """What was not heard when someone began to speak is taken out of the conversation."""
        id, ms = self._paused
        self._paused, self._cut_due = None, False
        await self._forget_unheard(self._aloud.cut(id, ms) if id else self._aloud.cut_all(), ms)
        await self._send("output_audio_buffer.resume")

    async def _forget_unheard(self, cut: list[tuple[str, str, str]], ms: float) -> None:
        for id, heard, rest in cut:
            if not rest or id not in self._items:
                continue
            self._shorten(id, heard)
            await self._save("cut", {"id": id, "text": heard})
            end = round(ms) if id == cut[0][0] and heard else 0
            await self._send("conversation.item.truncated", item_id=id, content_index=0, audio_end_ms=end)
        if self.options.duplex:
            above = self._history and self._history[-1]["role"] == "assistant"
            self._unheard = bool(above and any(rest for *_, rest in cut))

    async def _truncate(self, event: dict) -> None:
        """A client that follows OpenAI says itself how much of an item was heard, once it stopped playing."""
        id, ms = event.get("item_id"), event.get("audio_end_ms")
        if not self._aloud or not isinstance(id, str) or not self._aloud.knows(id):
            raise BadEvent("there is no spoken item with this item_id")
        if type(ms) not in (int, float) or ms < 0:
            raise BadEvent("audio_end_ms must be a number from 0")
        with suppress(TimeoutError):
            async with asyncio.timeout(1):  # an answer that was only just stopped is about to be an item
                while id not in self._items:
                    await asyncio.sleep(0.01)
        cut = self._aloud.cut(id, ms, later=False)
        await self._forget_unheard(cut, ms)
        if not cut[0][2]:  # all of it was heard, and that is what it asked for
            await self._send(
                "conversation.item.truncated", item_id=id, content_index=0, audio_end_ms=round(ms)
            )

    def _follow(self) -> Following | None:
        """Passes on the sound that is new to what writes it down while someone speaks, if there is such a thing."""
        if self._writes_down and self._ears.follow:
            if not self._following:
                self._speech = id = self._speech or _id("item")
                self._following = self._ears.follow(
                    self._ear.rate, lambda more: self._send_words(id, more), self._language
                )
            self._following.hear(self._ear.after(self._following.heard), self._ear.quiet_ms / 1000)
        return self._following

    def _guess_the_end(self) -> None:
        """In a pause that may be the end of what is said, has the model begin with the answer to it."""
        following = self._following
        if not (following and following.over):
            return self._drop_guess()  # they go on
        busy = self._calls or self._due or self._growing or self._once
        busy = busy or self._paused or self._writing and not self._writing.done()
        if (
            self._guess
            or busy
            or self.engine.hears
            or not (self.engine.ahead and self._turns["create_response"])
        ):
            return None

        async def asked() -> Asked | None:
            text = (await following.now()).strip()
            if self._ahead:
                await self._ahead.settled()
            if not text or self._calls or self._due or following is not self._following:
                return None
            then, answer = self._as_it_is(), Answer(self.options)
            then._said = [*self._said, _words(text)]
            return then._question(answer, then._prompt(answer))

        self._guess = Guess(self.engine, asked)

    def _drop_guess(self) -> None:
        if self._guess:
            self._guess.drop()
            self._guess = None

    async def _send_words(self, id: str, more: str) -> None:
        await self._send(
            "conversation.item.input_audio_transcription.delta", item_id=id, content_index=0, delta=more
        )

    async def _begin_speech(self) -> None:
        """Makes what is being said an item before it is complete, so that an early answer has something to follow."""
        self._speech = self._speech or _id("item")
        before = self._last_item()
        parts = [_recording(wav) for wav in self._ear.so_far()]
        item = _user_item(self._speech, [{"type": "input_audio", "transcript": None}])
        await self._say(item | {"status": "in_progress"}, parts)
        self._growing = parts
        await self._send("conversation.item.added", item=self._items[item["id"]], previous_item_id=before)

    def _grow(self, recordings: list[bytes]) -> None:
        """Puts the longer recording where the shorter one was, which may be before calls that it already led to."""
        id, last = self._growing[0].item_id, self._growing[-1]
        turns = [self._said, *(m["content"] for m in self._history if m["role"] == "user")]
        place = next(((turn, i) for turn in turns for i, part in enumerate(turn) if part is last), None)
        if place is None and id in self._items:  # that turn was dropped to make room, but the speech goes on
            self._said += self._growing
            place = self._said, len(self._said) - 1
        for i, wav in enumerate(recordings):
            part = _recording(wav)
            part.item_id = id
            if i < len(self._growing):
                self._growing[i].update(part)
                continue
            self._growing.append(part)  # one recording has a longest length, and the rest goes behind it
            if place:
                turn, at = place = place[0], place[1] + 1
                turn.insert(at, part)
                if turn is self._said and self._now and at <= self._now.said:
                    self._now.said += 1

    def _acted_on(self, parts: list[Part]) -> bool:
        """Whether an early answer already followed from this recording."""
        return not any(part is parts[0] for part in self._said)

    def _end_speech(self) -> tuple[str, list[Part]]:
        """The recording is complete, and nobody has to wait for an early answer that has found nothing to do yet."""
        parts, self._growing, self._more, self._last_words = self._growing, [], False, ""
        self._stop_listening()
        id = parts[0].item_id
        if id in self._items:  # or it was deleted while it was being said
            self._items[id]["status"] = "completed"
            self._finished = self._finished or self._acted_on(parts)
        if self._postponed:
            self._postponed = False
            self._want_answer()
        return id, parts

    async def _drop_speech(self) -> None:
        """The client doesn't want what is being said. If the model already acted on it, that part stays."""
        if not self._growing:
            return
        self._speech = None
        id, parts = self._end_speech()
        if id not in self._items:
            return
        if self._acted_on(parts):
            await self._finish_item(id, parts)
        else:
            self._remove(id)
            await self._save("deleted", {"id": id})
            await self._send("conversation.item.deleted", item_id=id)

    async def _finish_item(self, id: str, parts: list[Part], following: Following | None = None) -> None:
        await self._send("conversation.item.done", item=self._items[id], previous_item_id=self._before(id))
        if self._writes_down:
            self._unwritten.put_nowait((id, parts, following))

    def _before(self, id: str) -> str | None:
        ids = list(self._items)
        return ids[ids.index(id) - 1] if id in ids[1:] else None

    def _send_ahead(self, parts: list[Part]) -> None:
        for part in parts:
            for server in {self._ears} | ({self.engine} if self.engine.hears else set()):
                server.get_ready(part, self.id)

    async def _commit(self) -> str:
        """Gives the id of the item that it is now."""
        following, self._following = self._follow(), None
        if following:
            following.end(self._ear.quiet_ms / 1000)
        if self._growing:
            self._speech = None
            self._grow(self._ear.take())
            id, parts = self._end_speech()
            self._send_ahead(parts)
            await self._send("input_audio_buffer.committed", item_id=id, previous_item_id=self._before(id))
            if id in self._items:
                await self._finish_item(id, parts, following)
            return id
        id, before = self._speech or _id("item"), self._last_item()
        self._speech = None
        parts = [_recording(wav) for wav in self._ear.take()]
        self._send_ahead(parts)
        item = _user_item(id, [{"type": "input_audio", "transcript": None}])
        await self._say(item, parts)
        await self._send("input_audio_buffer.committed", item_id=id, previous_item_id=before)
        await self._send_item(item, before)
        if self._writes_down:
            self._unwritten.put_nowait((id, parts, following))
        if self._ahead:
            self._ahead.look()
        return id

    async def _write_down_forever(self) -> None:
        """Keeps in words what was said out loud, because recordings are not saved and names are easier to read."""
        while True:
            id, parts, following = await self._unwritten.get()
            try:
                await self._write_down(id, parts, following)
            finally:
                self._unwritten.task_done()

    async def _write_down(self, id: str, parts: list[Part], following: Following | None) -> None:
        pause, told, began = TRY_AGAIN, False, time.monotonic()
        while True:
            if id not in self._items:  # deleted in the meantime
                return
            try:
                async with asyncio.timeout(self.engine.silence):
                    if following:
                        reply = Reply(await following.now())
                    else:
                        reply = await self._ears.write_down(parts, self.customer, self.id)
                break
            except (
                Unavailable,
                TimeoutError,
            ) as e:  # these words are kept nowhere else, so it doesn't give up
                log.warning("session %s: a recording is not written down yet: %r", self.id, e)
                if not self.engine.hears and not told and time.monotonic() - began >= TELL_AFTER:
                    told = True
                    message = "speech can't be written down right now. The answer comes once it can"
                    await self._send_error("server_error", message)
            except EngineError as e:
                log.warning("session %s: a recording was not written down: %s", self.id, e)
                await self._send(
                    "conversation.item.input_audio_transcription.failed",
                    item_id=id,
                    content_index=0,
                    error={"type": "server_error", "message": str(e)},
                )
                return
            await asyncio.sleep(pause)
            pause = min(2 * pause, 5)
        self.used += reply.used
        text = reply.strip()
        if not text and self.options.duplex and any(part.item_id == id for part in self._said):
            self._remove(id)
            await self._save("deleted", {"id": id})
            await self._send("conversation.item.deleted", item_id=id)
            await self._play_on()
        if text and id in self._items:  # unless it was deleted in the meantime
            await self._save("heard", {"id": id, "text": text})
            self._heard[id] = text
            if id in self._items:  # it may also have been deleted while this was saved
                self._items[id]["content"] = [{"type": "input_audio", "transcript": text}]
            await self._send(
                "conversation.item.input_audio_transcription.completed",
                item_id=id,
                content_index=0,
                transcript=text,
                usage={"type": "duration", "seconds": round(sum(map(_seconds, parts)), 2)},
            )

    def _known(self, event: dict) -> str:
        id = event.get("item_id")
        if not isinstance(id, str) or id not in self._items:
            raise BadEvent("there is no item with this item_id")
        return id

    def _last_item(self) -> str | None:
        return next(reversed(self._items), None)

    async def _add_item(self, item: dict, after) -> None:
        id, before = item.get("id") or _id("item"), self._last_item()
        if not isinstance(id, str):
            raise BadEvent("the id of an item must be text")
        await self._add_new_item(id, item, before)
        if after is not None and after not in (before, id) and not (after == "root" and before is None):
            await self._name(["previous_item_id; the item was added at the end"])

    async def _add_new_item(self, id: str, item: dict, before: str | None) -> None:
        if item.get("type") == "function_call_output":
            call_id, output = item.get("call_id"), item.get("output")
            if not isinstance(call_id, str) or call_id not in {
                **self._calls,
                **self._reports,
                **self._left,
            }:
                raise BadEvent("no call with this call_id is waiting for a result")
            if not isinstance(output, str) or len(output) > MAX_TEXT_CHARS:
                raise BadEvent(f"output must be text of at most {MAX_TEXT_CHARS} characters")
            if id in self._items:
                raise BadEvent("another item has this id")
            in_time = self._is_in_time(call_id)
            told = {"in_time": True} if in_time else {}
            await self._save("result", {"id": id, "call_id": call_id, "output": output} | told)
            waited_for = call_id in self._calls
            self._add_result(id, call_id, output, in_time)
            if self._now and in_time:
                self._now.outdated = True
            if not waited_for:
                return await self._send_item(self._items[id], before)
            if self._live:
                self._result_at = time.monotonic()
                self._pictured.clear()
            self._changed.set()  # an answer may have been waiting for this
            return await self._send_item(self._items[id], before)
        content, role = item.get("content"), item.get("role")
        if item.get("type") != "message" or role not in ("user", "system", "assistant"):
            raise BadEvent("item must be a function_call_output or a message")
        if not isinstance(content, list) or not content:
            raise BadEvent("content must be a list with at least one part")
        if id in self._items:  # a client that lost its connection may not know that this had arrived
            return await self._send_item(self._items[id], before)
        if role != "user":
            text = _text_of(content, "output_text" if role == "assistant" else "input_text")
            if role == "system":
                shown = _user_item(id, content) | {"role": "system"}
                # Chat templates take a system message only at the very start.
                await self._say(shown, [_words(f"(From the app, not from the user:)\n{text}")])
            elif self._calls or self._now and self._now.released:
                raise BadEvent("send the results of all calls before you add what the assistant said")
            else:
                self._add_loaded(id, text)
                await self._save("loaded", {"id": id, "text": text})
            return await self._send_item(self._items[id], before)
        parts = []
        for part in content:
            match part:
                case {"type": "input_text", "text": str(text)} if 0 < len(text.strip()) <= MAX_TEXT_CHARS:
                    parts.append(_words(text.strip()))
                case {"type": "input_image", "image_url": image}:
                    parts.append(_image(image))
                case _:
                    raise BadEvent(
                        f"content must be input_text of 1 to {MAX_TEXT_CHARS} characters, or input_image with an "
                        "image_url; send frames and audio with input_image_buffer.append and "
                        "input_audio_buffer.append"
                    )
        shown = _user_item(id, [part for part in content if part["type"] == "input_text"])
        await self._say(shown, parts)
        if any(part["type"] == "image_url" for part in parts):
            self._live = self._live or len(parts) == 1
            self._pictures.add(id)
            self._newer = True
            if self._calls:
                self._meanwhile.add(id)
            self._notice_streams()
            if self._speech is None:  # some apps send one or two while someone speaks, and then no more
                self._shown_at = self._shown_at or time.monotonic()
            self._show_result()
            if self._watching:
                self._want_answer()
        await self._send_item(shown, before)

    def _notice_streams(self) -> None:
        """Opensky only sends its screen together with a request for an answer. A model that waited would wait forever."""
        if self._shown_at is not None and time.monotonic() - self._shown_at > BY_ITSELF:
            self._streams = True
        self._shown_at = None
        if self._ahead:
            self._ahead.patient = self._streams and not self._shown

    def _show_result(self) -> None:
        """A picture came, so the model can see what its last calls did."""
        self._result_at = None
        self._pictured.set()
        if self._now and self._now.unpictured:
            self._now.unchanged = self._now.unpictured = False

    async def _wait_for_picture(self, answer: Answer) -> None:
        """Apps made for other services ask for the next step together with a result, and send the screen a moment later.
        The model would then decide on the screen from before its own click. Over WebRTC, `Call` waits for the video."""
        if self._result_at is None or getattr(self.socket, "films", False):
            return
        wait = min(WAIT_FOR_MORE, WAIT_FOR_PICTURE) if self._meanwhile else WAIT_FOR_PICTURE
        left = self._result_at + wait - time.monotonic()
        try:
            await asyncio.wait_for(self._pictured.wait(), max(0, left))
        except TimeoutError:  # nothing changed, or the app shows nothing now
            answer.unpictured = self._streams and not self._shown and not self._meanwhile
            answer.unchanged = answer.unpictured
        self._result_at = None

    async def _send_item(self, item: dict, before: str | None) -> None:
        """Confirms that an item is saved. Pictures are not sent back."""
        await self._send("conversation.item.added", item=item, previous_item_id=before)
        await self._send("conversation.item.done", item=item, previous_item_id=before)

    # Answering

    async def _ask(self, options) -> None:
        options = older.settings(_dict(options or {}, "response"))
        options = {k: v for k, v in options.items() if v is not None}
        if options.get("conversation", "auto") != "auto" or "input" in options or "prompt" in options:
            raise BadEvent("an answer outside the conversation is not supported: conversation, input, prompt")
        ignored = _unknown(options, "", {*OPTIONS, "audio", "conversation", "metadata"})
        once, metadata = self._changed_options(options, ignored), options.get("metadata")
        if metadata is not None and (
            not isinstance(metadata, dict)
            or len(metadata) > 16
            or not all(isinstance(v, str) and len(k) <= 64 and len(v) <= 512 for k, v in metadata.items())
        ):
            raise BadEvent("metadata must be at most 16 names with text of at most 512 characters")
        # An agent that the user talks to while it carries out a call drops that call and asks anew. Opensky never says
        # how it went, and waiting for that would leave it without an answer for good.
        news = any(part.item_id not in self._pictures for part in self._said)
        if self._calls and news and not self.options.duplex:
            await self._save("left", {})
            self._leave_calls()
        self._once = replace(once, metadata=metadata) if options else None
        self._asked = True
        self._notice_streams()
        self._want_answer()
        self._join()
        await self._name([name for name in ignored if name not in OPENAIS])

    def _stop(self, why: str) -> bool:
        """Stops the answer that is being written. One that is complete is already saved, and goes ahead."""
        if self._starting and not self._stopped:
            self._stopped = why
            return True
        if self._aloud and why not in (JOINED, RECALLED) and self._aloud.stop() and self._saying:
            self._stopped = why
            return True
        if self._stop_listening() or self._writing is None or self._writing.done() or self._stopped:
            return False
        self._stopped = why
        self._writing.cancel()
        return True

    def _join(self) -> None:
        """With `duplex`, what is new joins the answer that is being written, once it is in words."""
        answer = self._now
        if not (self.options.duplex and answer and not (answer.early or answer.known or self._once)):
            return

        async def join() -> None:
            with suppress(TimeoutError):
                await asyncio.wait_for(self._unwritten.join(), WAIT_FOR_WORDS if self.engine.hears else None)
            if answer.text and not self._paused:  # half a sentence is begun anew by most models
                with suppress(TimeoutError):
                    await asyncio.wait_for(answer.sentence_over.wait(), MAY_FINISH)
            outdated = answer.outdated and not (answer.text or answer.calls or answer.released)
            news = outdated or len(self._said) > answer.said
            if self._now is answer and answer.asked and news and not self._once:
                self._stop(JOINED)

        if self._joining:
            self._joining.cancel()
        self._joining = asyncio.create_task(join(), name="join")

    async def _go_on_with_news(self, answer: Answer) -> None:
        """What the model has written stays, and it writes on after what came in the meantime."""
        self._stopped = ""
        answer.again, answer.still, answer.check = False, 0, None
        if answer.text.strip():
            before = self._last_item()
            await self._keep(answer, [], "incomplete")
            await self._end_text(answer, "incomplete", before)
            answer.item_id, answer.cut = _id("item"), True
        answer.text = ""
        self._now, answer.asked = answer, False

    async def _tell_joined(self, answer: Answer, items: list[str]) -> None:
        """Nothing else says that no answer of its own will come to these."""
        where = {"response_id": answer.id, "output_from": len(answer.output)}
        await self._send("response.joined", **where, item_ids=list(dict.fromkeys(filter(None, items))))

    async def _leave_running(self) -> bool:
        """With `duplex`, what someone says is answered while a function still runs. False if it is to wait."""
        if not (self.options.duplex and self._due and any(map(self._is_new, self._said))):
            self._news_at = None
            return False
        if self._news_at is None:
            self._news_at = time.monotonic()
        if (left := self._news_at + MAY_END - time.monotonic()) > 0:  # most are done by then
            asyncio.get_running_loop().call_later(left, self._changed.set)
            return False
        self._news_at = None
        await self._save("left", {"running": True})
        self._leave_calls(running=True)
        return True

    async def _drop_asked(self, why: str) -> bool:
        """Ends an answer that the client asked for and that has not begun. False if there is none."""
        if not (self._asked and self._due):
            return False
        answer = Answer(self._once or self.options, False)
        self._due = self._asked = self._watching = self._more = False
        self._once = None
        await self._begin(answer)
        details = {"type": "cancelled", "reason": why}
        await self._send("response.done", response=answer.end(self.model, "cancelled", details))
        return True

    def _stop_listening(self) -> bool:
        """Ends an early answer that the client doesn't know of. One that has begun a call goes on. False if there is
        none."""
        quiet = self._now and self._now.early and not self._now.told
        if not quiet or self._writing is None or self._writing.done():
            return False
        self._writing.cancel()
        return True

    def _want_answer(self) -> None:
        self._due = True
        self._changed.set()

    async def _answer_forever(self) -> None:
        while True:
            still, wait = 0, LOOK_AGAIN if self._shown else self._patience if self._streams else None
            try:
                await asyncio.wait_for(self._changed.wait(), wait if self._watching else None)
                self._patience = LOOK_AGAIN
            except TimeoutError:  # so that a wrong choice to wait gets another chance
                still = 0 if self._shown else wait
                self._patience = min(2 * self._patience, SELDOM)
                self._due = bool(still or self._frame or not self._reporting(self.options))
            self._changed.clear()
            if (
                self._calls and not await self._leave_running()
            ):  # it answers once it knows how its last actions went
                continue
            if self._due and self._growing and not self._once and not self._has_typed():
                self._due, self._postponed, self._more, self._last_words = False, True, True, ""
            if self._due:
                again = self._looks_again()
                covered = self._covered and self._asked and not (self._once or self._said or self._frame)
                self._covered = False
                self._due = self._watching = self._more = self._asked = False
                if covered:
                    await self._answer_nothing()
                    continue
                if again:
                    self._forget_pictures()
                known, self._recalled, check, self._check = self._recalled, None, self._check, None
                if not again or known and known[0] is not self._frame:
                    known = None
                await self._answer(
                    again=again, still=still if again else 0, known=known, check=check if again else None
                )
            elif self._more and self._growing:
                self._more = self._watching = False
                await self._answer(early=True)
            if self._ahead:
                self._ahead.answered()

    async def _answer_nothing(self) -> None:
        """Ends an answer that was asked for while the model server was away. The one before it already saw everything.
        Asked once more, the model has nothing to answer, and says something like "Please provide more context"."""
        answer = Answer(self.options, False)
        await self._begin(answer)
        await self._send("response.done", response=answer.end(self.model, "completed"))

    def _looks_again(self) -> bool:
        """Whether the model chose to wait, and nothing was asked since."""
        said, before = ([part.item_id for part in parts] for parts in (self._said, self._waits_for))
        new = said[len(before) :]
        same = said[: len(before)] == before and self._pictures.issuperset(new) and not (new and self._asked)
        return self._watching and same and not self._once

    def _forget_pictures(self) -> None:
        """While it waits, only the newest pictures count. A screen can go on changing for hours."""
        old = [id for id in dict.fromkeys(p.item_id for p in self._said) if id in self._pictures]
        old = old[: -self.max_frames]
        self._said = [part for part in self._said if part.item_id not in old]

    def _has_typed(self) -> bool:
        """Whether something in writing is not answered yet. That doesn't wait until someone stops speaking."""
        said = (self._items.get(part.item_id) for part in self._said)
        return any(all(part["type"] != "input_audio" for part in item["content"]) for item in said if item)

    async def _begin(self, answer: Answer) -> None:
        if not answer.told:
            answer.told = True
            await self._send("response.created", response=answer.describe("in_progress"))

    async def _recall_forever(self) -> None:
        """Compares each frame with those that the model judged. If one of them shows something to report, that doesn't
        wait for the answer that the model is writing about an older frame."""
        while True:
            await self._framed.wait()
            self._framed.clear()
            if not (frame := self._frame):
                continue
            about, picture = self._asked_about(), await asyncio.to_thread(_pixels, frame)
            if self._framed.is_set():  # there is a newer one
                continue
            known = None
            if picture is not None and self._shows_what_is_so() and about == self._asked_about():
                self._reflexes.about(about)
                known = self._reflexes.recall(picture)
            new = known and any(
                so and self._so.get(_report(name), 0) is not None for name, so in known.so.items()
            )
            if type(known) is Likely and not new:
                known = None  # nothing to do at once, so the model may as well look first
            self._recalled = known and (frame, known)
            if new and self._now and not self._now.known:
                self._stop(RECALLED)
            if self._watching or self._stopped == RECALLED:
                self._want_answer()

    def _shows_what_is_so(self) -> bool:
        """Whether the model is asked about each frame by itself, and nothing else is going on."""
        watching = self._now.again and not self._now.released if self._now else self._watching
        return watching and not (self._calls or self._once) and self._judges(self.options)

    def _judges(self, options: Options) -> bool:
        """Whether the model is asked at each look what is so."""
        return any(tool.get("once") and not _takes(tool) for tool in options.usable()[0])

    def _asked_about(self) -> tuple:
        """All that the model is told besides the newest frame."""
        said = (*(m.item_id for m in self._history), *(p.item_id for p in self._said))
        return self.options.instructions, json.dumps(self.options.tools), *said

    async def _learn(self, answer: Answer) -> None:
        if answer.so is None or not answer.frames or answer.said != len(self._said):
            return  # with something said since, it would be asked something else now
        about, picture = self._asked_about(), await asyncio.to_thread(_pixels, answer.frames[0])
        if picture is None or about != self._asked_about():
            return
        self._reflexes.about(about)
        if answer.check and answer.check.so != answer.so:
            log.info("session %s: the model sees it differently than before", self.id)
            metrics.add("openpersist_reflexes_wrong_total", model=self.model)
        reflexes = copy.copy(self._reflexes)  # which can be asked in the meantime
        await asyncio.to_thread(reflexes.learn, picture, answer.so, answer.check)
        if about == self._asked_about():
            self._reflexes = reflexes

    async def _answer(
        self,
        early: bool = False,
        again: bool = False,
        still: float = 0,
        known: tuple[dict, Known] | None = None,
        check: tuple[dict, Likely] | None = None,
    ) -> None:
        """An early answer comes while someone is still speaking. The client only hears of it once it begins a call."""
        answer = self._now = Answer(self._once or self.options, early)
        answer.again, answer.still = again, still
        answer.resumes, self._resumes = "" if early or self._said else self._resumes, ""
        if known:
            answer.frames, answer.known = [known[0]], known[1]
        elif check:
            answer.frames, answer.check = [check[0]], check[1]
        self._once = None
        self._stopped = ""
        if not early:
            self._starting = True
            try:
                await self._begin(answer)
            finally:
                self._starting = False
        while True:
            self._writing = asyncio.create_task(self._write(answer))
            if self._stopped:
                self._writing.cancel()
            try:
                await asyncio.wait({self._writing})
            finally:
                self._writing.cancel()
            answer.asked = True
            self._let_go()
            if self._writing.cancelled() or self._writing.exception():
                await self._take_back(answer)
            joined = self._writing.cancelled() and self._stopped == JOINED
            if not joined or answer.released:
                break
            await self._go_on_with_news(answer)
        status, details = "completed", None
        if self._writing.cancelled() or self._writing.exception():
            answer.calls = list(answer.released)
        if (
            early
            and not answer.released
            and (
                self._writing.cancelled()
                or self._writing.exception()
                or all(call["name"] in (WAIT, *self._reporting(answer.options)) for call in answer.calls)
            )
        ):
            return await self._end_early(answer)
        if joined:
            pass  # what came is answered together with the results of the calls that are out
        elif self._writing.cancelled():
            reason = "turn_detected" if self._stopped == RECALLED else self._stopped
            status, details = "cancelled", {"type": "cancelled", "reason": reason}
        elif isinstance(error := self._writing.exception(), TooLong):
            status, details = "incomplete", {"type": "incomplete", "reason": "max_output_tokens"}
            most = (answer.options.most or MAX_REPLY) + self.engine.thoughts
            if 0 < self._last.output < most:  # the prompt left no room for more
                self.engine.context = self._last.input + self._last.output
        elif isinstance(error, EngineError):
            self._now = None
            log.warning("session %s: no answer: %s", self.id, error)
            details = {"type": "failed", "error": {"type": "server_error", "message": str(error)}}
            await self._send("response.done", response=answer.end(self.model, "failed", details))
            await self._send_error("server_error", str(error))
            return
        elif error:
            raise error

        reporting = self._reporting(answer.options)
        actions = [call for call in answer.calls if call["name"] not in (WAIT, *reporting)]
        reports = [call for call in answer.calls if call["name"] in reporting]
        # Gemma 4 also ends an answer without a word when it sees nothing to do.
        # An answer that was cut off with nothing to show for it must not end the watching either.
        silent = status != "cancelled" and not answer.text and not answer.calls
        free = answer.options.choice == "auto"
        # Whatever else it says or does, and also if the first picture is still to come.
        still_runs = any(
            message["content"] == RUNNING for message in self._left.values()
        )  # its result comes later
        stops = status == "completed" and not answer.calls
        goes_on = answer.beside_work and stops and not still_runs
        self._resumes = (RESUMES if answer.text else STILL) if goes_on else ""
        self._resumed = bool(actions) and bool(answer.resumes or answer.beside_work)
        reports_later = any(tool.get("once") for tool in answer.options.usable()[0])
        on_watch = reports_later and free and status != "cancelled"
        waits = answer.calls and self._may_wait(answer) or silent and free and self._shown
        if status == "cancelled" and self._stopped == RECALLED:
            self._watching = True  # it still waits for the same
        else:
            self._watching = not actions and bool(on_watch or waits)
            self._waits_for = self._said[: answer.said]
            if answer.frames:
                self._waited_on = answer.frames[0] if self._watching else None
        if status != "completed" or not answer.frames or (answer.text or actions) and not reports:
            reports = []  # it didn't judge the picture
        elif reporting:
            reports = self._new(reports, answer.frames[0].seen)
        before = self._last_item()
        if answer.released:
            if answer.text:
                more = {"reply": answer.reply_id, "id": answer.item_id, "text": answer.text}
                done, aloud = "completed" if status == "completed" else "incomplete", answer.options.aloud
                self._add_more_text(*more.values(), done, aloud)
                await self._save("more_text", more | {"aloud": True} if aloud else more)
                await self._end_text(answer, status, before)
            for call in actions:
                if call not in answer.released:
                    await self._release(answer, call)
            self._now = None
            actions, before = [], self._last_item()
        elif answer.text or actions:
            await self._keep(answer, actions, status)
            if answer.text:
                before = await self._end_text(answer, status, before)
        elif (
            self._watching
            and (self._frame and self._frame not in answer.frames)
            or (self._watching and any(p.item_id in self._pictures for p in self._said[answer.said :]))
        ):  # the screen changed while it was thinking
            self._want_answer()
        for call in reports:
            self._add_report(call)
            await self._save("report", call)
        if known:
            metrics.add(
                "openpersist_reflexes_total", model=self.model, kind=type(answer.known).__name__.lower()
            )
            if type(answer.known) is Likely and status == "completed":
                self._check = known
                self._want_answer()  # from the model this time
        elif self._reflexes and status == "completed" and not (answer.output or actions):
            await self._learn(answer)
        for call in actions + reports:
            before = await self._send_call(answer, call, before)
        if self._aloud:
            status, details = await self._say_the_rest(status, details)
        await self._send("response.done", response=answer.end(self.model, status, details))
        self._unheard = False
        if self._resumes:
            self._want_answer()

    async def _end_text(self, answer: Answer, status: str, before: str | None) -> str:
        """Returns the id of the item that it is, for the one after it."""
        done, aloud = "completed" if status == "completed" else "incomplete", answer.options.aloud
        item = _message(answer.item_id, done, answer.text, aloud)
        answer.output.append(item)
        at = answer.at(answer.text_at) | {"item_id": item["id"], "content_index": 0}
        if aloud:
            of_answer = answer.at(answer.text_at)

            async def said() -> None:
                await self._send("response.output_audio.done", **at)
                part = {"type": "audio", "transcript": item["content"][0]["transcript"]}
                await self._send("response.content_part.done", **at, part=part)
                await self._send("response.output_item.done", **of_answer, item=item)

            await self._send("response.output_audio_transcript.done", **at, transcript=answer.text)
            self._aloud.end(item["id"], said)
            await self._send_item(item, before)
            return item["id"]
        await self._send("response.output_text.done", **at, text=answer.text)
        await self._send("response.content_part.done", **at, part={"type": "text", "text": answer.text})
        await self._send("response.output_item.done", **answer.at(answer.text_at), item=item)
        await self._send_item(item, before)
        return item["id"]

    async def _say_the_rest(self, status: str, details: dict | None) -> tuple[str, dict | None]:
        """Waits until all of an answer was said, or someone stopped it. Its calls went out before."""
        self._saying, stopped = True, self._stopped
        try:
            await self._aloud.finished()
        finally:
            self._saying = False
        if problem := self._aloud.problem:
            self._aloud.problem = ""
            await self._send_error("server_error", problem)
        if self._stopped != stopped:
            return "cancelled", {"type": "cancelled", "reason": self._stopped}
        return status, details

    async def _send_call(self, answer: Answer, call: dict, before: str | None) -> str:
        item = _call_item(call)
        answer.output.append(item)
        if call["call_id"] not in answer.begun:
            await self._add_to_call(answer, **call)
        at = answer.at(answer.begun[call["call_id"]]["place"])
        where = at | {"item_id": item["id"], "call_id": call["call_id"]}
        # Some clients, such as Pipecat, only carry out a call whose item they have seen.
        await self._send("conversation.item.added", item=item, previous_item_id=before)
        saw = {"picture": picture_id(answer.frames[0]["image_url"]["url"])} if answer.frames else {}
        await self._send("response.function_call_arguments.done", **(where | call | saw))
        await self._send("response.output_item.done", **at, item=item)
        await self._send("conversation.item.done", item=item, previous_item_id=before)
        return item["id"]

    async def _release(self, answer: Answer, call: dict) -> None:
        """Gives the client a call to carry out while the model may still be writing the next one. Nothing takes it back:
        from here on, whatever happens to the rest of the answer, the model has made this call."""
        before = self._last_item()
        answer.released.append(call)
        if len(answer.released) == 1:
            answer.reply_id = answer.item_id
            await self._keep(answer, [call], "completed")
            self._now, answer.said = answer, 0
            if answer.text:
                before = await self._end_text(answer, "completed", before)
            # What it may say behind this is an item of its own.
            answer.item_id, answer.text = _id("item"), ""
        else:
            self._add_call(answer.reply_id, call)
            await self._save("call", {"reply": answer.reply_id, "call": call})
        await self._send_call(answer, call, before)

    def _reporting(self, options: Options) -> tuple[str, ...]:
        """The functions that are called once for each time that something is so. Without a picture, they are like others."""
        tools = options.usable()[0] if self._shown else ()
        return tuple(tool["name"] for tool in tools if tool.get("once"))

    def _new(self, calls: list[dict], now: float) -> list[dict]:
        """Those that report something that wasn't so before. The model says at each look what is so.

        `now` is when the picture came. By the time of the answer, something that was gone may be back."""
        new = []
        seen = {_what(call, self.options.tools.get(call["name"], {})): call for call in calls}
        for what, gone in self._so.items():
            if gone is None and what not in seen:
                self._so[what] = now
        for what, call in seen.items():
            gone = self._so.get(what, float("-inf"))
            if gone is not None and now - gone >= GONE:
                new.append(call)
            self._so[what] = None
        return new

    async def _end_early(self, answer: Answer) -> None:
        """Nothing came of it. If the client saw a call begin, it is told as if speech had stopped the answer."""
        self._now = None
        error = None if self._writing.cancelled() else self._writing.exception()
        if error and not isinstance(error, EngineError):
            raise error
        if error and not isinstance(
            error, NotYet
        ):  # the answer after the speech says so, if it still fails then
            log.warning("session %s: no early answer: %s", self.id, error)
        answer.calls.clear()
        details = {"type": "cancelled", "reason": self._stopped or "turn_detected"}
        done = answer.end(self.model, "cancelled" if answer.told else "not_yet", details)
        if answer.told:
            await self._send("response.done", response=done)

    async def _add_to_call(self, answer: Answer, call_id: str, name: str, arguments: str) -> None:
        """Passes on what the model has written of a call, before anyone knows how it ends."""
        await self._begin(answer)
        if call_id not in answer.begun:
            item = _call_item({"call_id": call_id, "name": name, "arguments": ""}) | {"status": "in_progress"}
            begun = answer.begun[call_id] = {"item": item, "place": answer.place()}
            await self._send("response.output_item.added", **answer.at(begun["place"]), item=item)
        item, place = answer.begun[call_id]["item"], answer.begun[call_id]["place"]
        item["arguments"] += arguments
        about = answer.at(place) | {"item_id": item["id"], "call_id": call_id}
        await self._send("response.function_call_arguments.delta", **about, delta=arguments)

    async def _take_back(self, answer: Answer) -> None:
        """Ends the calls that the client saw begin and that nobody will ask it to carry out."""
        kept = {call["call_id"] for call in answer.released}
        begun, answer.begun = answer.begun, {id: call for id, call in answer.begun.items() if id in kept}
        answer.call_ids = []
        await self._break_off(answer, [call for id, call in begun.items() if id not in kept])

    async def _break_off(self, answer: Answer, begun: Iterable[dict]) -> None:
        for call in begun:
            item = call["item"] | {"status": "incomplete"}
            await self._send("response.output_item.done", **answer.at(call["place"]), item=item)

    async def _write(self, answer: "Answer") -> None:
        """Waits for a model server that is away, for as long as it takes. The client is told once."""
        if answer.known:
            answer.said = len(self._said)
            answer.calls = _told(
                {"name": LOOK, "call_id": answer.call_id(0), "arguments": json.dumps(answer.known.so)}
            )
            return
        await self._wait_for_picture(answer)
        if answer.early:
            return await self._write_early(answer)
        if self._ahead:  # the time until the words are there is enough to read a picture
            self._ahead.hurry()
        with suppress(TimeoutError):  # then it answers from the sound alone, if it can hear
            await asyncio.wait_for(self._unwritten.join(), WAIT_FOR_WORDS if self.engine.hears else None)
        pause, told, away, began, wrong_call = 0, False, False, time.monotonic(), []
        # The first picture after a call can be from before the app has reacted. Gemma 4 12B then chose an entry of a menu
        # that was closed already, and did a finished task again.
        anew = LOOKS_ANEW if self._history and self._history[-1]["role"] == "tool" else 0
        answer.unchanged = answer.unchanged or await self._changed_nothing()
        while True:
            self._newer = False
            if self._cut_due:
                await self._cut_aloud()
            try:
                prompt = self._prompt(answer) + wrong_call
                self._covered = away and self._asked and not self._once
                answer.asked, answer.outdated = True, False
                self._let_go()
                if self.options.duplex and self._due and not self._once:  # all of it is in this prompt
                    self._due = self._asked = False
                    await self._tell_joined(answer, [part.item_id for part in self._said[: answer.said]])
                if self._ahead:
                    await self._ahead.make_way(prompt)
                return await self._stream(answer, prompt, anew > 0)
            except Newer:
                await self._take_back(answer)
                anew -= 1
                shown = {part.item_id for part in self._said[: answer.said]}
                self._meanwhile |= shown & self._pictures  # older than what the call led to
                continue
            except WrongCall as e:
                await self._take_back(answer)
                if answer.text or wrong_call:
                    raise
                log.warning("session %s: asked again: %s", self.id, e)
                text = (
                    "(From the app, not from the user:)\n"
                    f"Your last call was not carried out: {e}. "
                    "Try again, or say that you are done if nothing is left to do."
                )
                wrong_call = [{"role": "user", "content": [_words(text)]}]
                continue
            except TooMuch as e:
                if not self._forget(len(self._history) // 2):
                    raise EngineError(f"{e}, even without what came before. Delete some of it") from e
                log.info("session %s: forgot the older half: %s", self.id, e)
                continue
            except Unavailable as e:
                if answer.text:  # the client already has a part of it
                    raise
                away = True
                await self._take_back(answer)
                log.warning("session %s: no answer yet: %s", self.id, e)
                metrics.add("openpersist_model_away_total", model=self.model)
                if not told and time.monotonic() - began >= TELL_AFTER:
                    told = True
                    await self._send_error(
                        "server_error", f"{e}. The answer comes by itself once the model is ready"
                    )
            await asyncio.sleep(pause)
            pause = min(2 * pause, 5 if told and not self.engine.sleeps else TRY_AGAIN) or TRY_AGAIN

    async def _write_early(self, answer: Answer) -> None:
        """Asks once, and leaves everything that goes wrong to the next time: that has more of the speech anyway."""
        id = self._growing[0].item_id
        if id not in self._items:
            raise NotYet("what is being said was deleted")
        self._grow(self._ear.so_far())
        if self._writes_down:  # from half a sentence of sound alone, Gemma 4 12B did not know what was asked
            try:
                async with asyncio.timeout(self.engine.silence):
                    if self._following:  # already on its way
                        reply = Reply(await self._following.now())
                    else:
                        reply = await self._ears.write_down(list(self._growing), self.customer, self.id)
            except TimeoutError as e:
                raise Unavailable("speech was not written down in time") from e
            self.used += reply.used
            text = reply.strip()
            if text in ("", self._last_words):
                raise NotYet("no new words")
            self._heard[id] = self._last_words = text
        prompt = self._prompt(answer)
        if self._ahead:
            await self._ahead.make_way(prompt)
        await self._stream(answer, prompt)

    async def _changed_nothing(self) -> bool:
        """Whether an app that sends its screen as messages shows the same after the last step as before it. The app
        is told, and what to do about it is up to the app."""
        done = [i for i, message in enumerate(self._history) if message["role"] == "assistant"]
        if not done:
            return False
        after_call = self._history[-1]["role"] == "tool" and not any(map(self._is_new, self._said))
        # MiniSkydive has the model write its commands as text, and asks for each next step in words
        in_words = not self.options.tools and all(part["type"] != "input_audio" for part in self._said)
        if not (after_call or in_words):
            return False
        turns = [m["content"] if m["role"] == "user" else [] for m in self._history] + [self._said]

        def newest(turns: list[list[dict]]) -> Part | None:
            shown = [part for turn in turns for part in turn if _kind(part) == "image_url"]
            return next((part for part in reversed(shown) if part.item_id in self._pictures), None)

        before, after = newest(turns[: done[-1]]), newest(turns[done[-1] :])
        if before is None or after is None:
            return False
        return await asyncio.to_thread(_same, before, after)

    def _next_start(self) -> Start | None:
        """How the next prompt will begin, up to where something is still open. Changes nothing."""
        if self._calls or self._due or not (self._frame or self._history):
            return None
        if self._result_at is not None:  # the picture that shows what a call changed is still on its way
            return None
        if self.options.effort:  # the prompt can begin in another way then
            return None
        said = []
        for part in self._said:
            unwritten = part["type"] == "input_audio" and not self.engine.hears
            if any(part is p for p in self._growing) or (unwritten and part.item_id not in self._heard):
                break
            said.append(part)
        # After a call's result the model goes on by itself. Otherwise the user will say something new, and then older
        # frames go. What that will be stands here as a part of its own, and is cut off below.
        open_end = _words("")
        goes_on = not self._said and self._history and self._history[-1]["role"] == "tool"
        guess = self._as_it_is()
        guess._said = said if goes_on else [*said, open_end]
        messages = guess._prompt(Answer(self.options))
        parts = messages[-1]["content"]
        if isinstance(parts, list):
            end = next((i for i, part in enumerate(parts) if part is open_end), len(parts))
            messages[-1] = messages[-1] | {"content": parts[:end]}
            if not end:
                messages.pop()
        return messages, self._tools(Answer(self.options))[0]

    def _as_it_is(self) -> "Conversation":
        """A copy to try out what a prompt would be. Making one drops what is old."""
        now = copy.copy(self)
        now._history = [
            message | {"content": list(message["content"])} if message["role"] == "user" else message
            for message in self._history
        ]
        now._earlier, now._growing = list(self._earlier), []
        return now

    def _question(self, answer: "Answer", messages: list[dict]) -> Asked:
        """What the model server is asked for this answer."""
        tools, must_call = self._tools(answer)
        how = {"must_call": must_call, "max_tokens": answer.options.most}
        if not answer.options.parallel:
            how["one_call"] = True
        if answer.options.temperature is not None:
            how["temperature"] = answer.options.temperature
        if answer.options.effort:
            how["effort"] = answer.options.effort
        return (messages, tools, self.customer, self.id), how

    def _prompt(self, answer: "Answer") -> list[dict]:
        if (
            self._growing and not answer.early
        ):  # it is about something else, and leaves out what is being said
            speech = [part for part in self._said if part.item_id == self._growing[0].item_id]
            self._said = [part for part in self._said if part.item_id != self._growing[0].item_id] + speech
            answer.said = len(self._said) - len(speech)
        else:
            answer.said = len(self._said)
        if not answer.check:
            answer.frames = [self._frame] if self._frame else []
        self._trim(bool(answer.frames))
        instructions = answer.options.instructions
        messages = [{"role": "system", "content": instructions}] if instructions else []
        if self._earlier:  # what they asked for may still hold, long after the turns around it are gone
            text = "Earlier in this session the user said:\n" + "\n".join(
                f"- {part['text']}" for part in self._earlier
            )
            messages.append({"role": "user", "content": [_words(text)]})
        history, said = self._in_order(self._said[: answer.said])
        for message in history:
            if message["role"] == "user":
                message = message | {"content": self._with_words(message["content"])}
            messages.append(message)
        hint = []
        if answer.early or self._finished:
            hint = [_words(STILL_SPEAKING if answer.early else FINISHED)] if self.options.notes else []
        elif answer.cut and answer.said:
            hint = [] if self._unheard else [_words(CUT)]
            roles = [message["role"] for message in history]
            while roles[-1:] == ["assistant"]:  # what it wrote until then
                roles.pop()
            # A word about the last result, with more of the work to come: after the answer it is asked for the rest.
            answer.beside_work = self.options.duplex and roles[-1:] == ["tool"] and self._speaks_up(said)
        elif answer.resumes:
            hint = [_words(answer.resumes)]
        elif self.options.duplex and history and history[-1]["role"] == "tool" and self._speaks_up(said):
            answer.beside_work = True
            hint = [_words(WORKING)]
        elif self._resumed and history and history[-1]["role"] == "tool":
            answer.beside_work = True
        elif not (answer.said or answer.frames) and self._has_said_all():
            hint = [_words(NOTHING_NEW if self._may_wait(answer) else GO_ON)]
        elif answer.again and self._may_wait(answer):
            hint = [_words(STILL_THE_SAME.format(seconds=answer.still) if answer.still else LOOKS_AGAIN)]
            if any(tool["name"] == LOOK for tool in self._tools(answer)[0]):
                others = [
                    name for name in self._reporting(answer.options) if _takes(answer.options.tools[name])
                ]
                more = f", or call {' or '.join(others)} if what it reports is so" if others else ""
                hint = [_words(REPORTS.format(others=more))]
            hint = hint if self.options.notes else []
        if answer.said or answer.frames or hint:
            # Frames come first: Gemma 4 E4B missed the button when the words came before the screen.
            before = (
                self._waited_on
                if self.shows_before and answer.again and not self._reports_now(answer)
                else None
            )
            earlier = []
            if before and answer.frames and before is not answer.frames[0]:
                earlier = [_words(BEFORE), before, _words(NOW)]
            unheard = [_words(UNHEARD)] if self._unheard and answer.said else []
            content = earlier + answer.frames + unheard + self._with_words(said) + hint
            messages.append({"role": "user", "content": content})
        return messages

    def _reports_now(self, answer: Answer) -> bool:
        """Whether it is asked what is so now, for functions that are called once each time."""
        return any(tool["name"] == LOOK for tool in self._tools(answer)[0])

    def _speaks_up(self, said: list[Part]) -> bool:
        """Whether the user is in this, and not only the app."""
        items = (self._items.get(part.item_id) for part in said if self._is_new(part))
        return any(item and item.get("role") == "user" for item in items)

    def _is_new(self, part: Part) -> bool:
        """Whether this came from the user, and is not the screen."""
        return _is_asked(part) and part.item_id not in self._pictures

    def _has_said_all(self) -> bool:
        """Whether the last thing in the history is an answer of the model, and not one that it should finish."""
        roles = [message["role"] for message in self._history[-2:]]
        if roles[-1:] != ["assistant"]:
            return False
        last = self._items.get(self._history[-1].item_id, {})
        return last.get("status") != "incomplete" or roles[0] == "assistant" and len(roles) == 2

    def _with_words(self, parts: list[Part]) -> list[dict]:
        """Puts what was written down behind each recording. With both, Gemma 4 12B typed more names right (20 of 30)
        than from the sound (10) or the words (15) alone."""
        shown = []
        for i, part in enumerate(parts):
            heard = self.engine.hears or part["type"] != "input_audio"
            if heard:
                shown.append(part)
            goes_on = i + 1 < len(parts) and parts[i + 1].item_id == part.item_id
            if part["type"] != "input_audio" or goes_on:
                continue
            text = self._heard.get(part.item_id)
            if not heard:
                shown.append(_words(text or NOT_WRITTEN))
            elif text:
                shown.append(_words(f"(What the user just said, written down: {text})"))
        return shown

    def _may_wait(self, answer: Answer) -> bool:
        """Whether the model can choose to do nothing yet: there is something to look at, or more to hear."""
        able = self.engine.calls_tools and answer.options.choice == "auto"
        sees = self._shown or self._streams and answer.options.usable()[0]  # a chat may also show a photo
        return able and bool(sees or self._turns.get(EARLY) or answer.resumes)

    def _tools(self, answer: Answer) -> tuple[list[dict], bool]:
        """What the model may call now, and whether it must."""
        tools, must_call = answer.options.usable()
        wait = [WAIT_TOOL] * self._may_wait(answer)
        if wait and (reporting := self._reporting(answer.options)):
            if answer.early:  # what someone says is not a time to look
                tools = [tool for tool in tools if tool["name"] not in reporting]
            else:
                so = {
                    tool["name"]: {"type": "boolean", "description": tool["description"]}
                    for tool in tools
                    if tool["name"] in reporting and not _takes(tool)
                }
                if so:
                    tools = [tool for tool in tools if tool["name"] not in so]
                    parameters = {
                        "type": "object",
                        "properties": so,
                        "required": list(so),
                        "additionalProperties": False,
                    }
                    wait = [LOOK_TOOL | {"parameters": parameters}]
        return [{k: v for k, v in tool.items() if k != "once"} for tool in tools] + wait, must_call

    async def _stream(self, answer: "Answer", messages: list[dict], anew: bool = False) -> None:
        """If anything goes wrong after a call was released, the answer ends with what was released. The model is asked
        again once it has the results, and knows nothing of the rest, so it writes that anew."""
        try:
            await self._stream_all(answer, messages, anew)
        except TooLong:
            raise
        except EngineError as e:
            if not answer.released:
                raise
            log.warning("session %s: the answer ends after its last good call: %s", self.id, e)
            await self._take_back(answer)
            answer.calls = list(answer.released)

    async def _stream_all(self, answer: "Answer", messages: list[dict], anew: bool) -> None:
        asked = self._question(answer, messages)
        tools = asked[0][1]
        reporting = self._reporting(answer.options)
        plain = [tool["name"] for tool in tools if _takes_nothing(tool)]
        calls, unsaid = [], 0
        started, first = time.monotonic(), True
        ready = Ready(answer.options.parallel)
        guess, self._guess = self._guess, None
        begun = guess and guess.take(asked)
        if guess:
            outcome = "right" if begun else "wrong"
            metrics.add("openpersist_guesses_total", model=self.model, outcome=outcome)
        async for part in begun or self.engine.stream(*asked[0], **asked[1]):
            if first:
                first = False
                metrics.time("openpersist_first_part_seconds", time.monotonic() - started, model=self.model)
            if anew and self._newer and not (answer.text or answer.released):
                raise Newer
            match part:
                case str() if answer.early:
                    unsaid += len(part)
                    if unsaid > MAX_EARLY_TEXT and not answer.told:
                        raise NotYet("the model talks, and calls nothing")
                case str() if answer.released and not (answer.text or part.strip()):
                    pass  # an empty line between two calls
                case str():
                    aloud = answer.options.aloud
                    if not answer.text:
                        answer.text_at = answer.place()
                        self._unheard = False
                        item = _message(answer.item_id, "in_progress")
                        await self._send("response.output_item.added", **answer.at(answer.text_at), item=item)
                        at = answer.at(answer.text_at) | {"item_id": answer.item_id, "content_index": 0}
                        empty = {"type": "audio", "transcript": ""} if aloud else {"type": "text", "text": ""}
                        await self._send("response.content_part.added", **at, part=empty)
                        if aloud:
                            style = replace(answer.options.style, language=self._language)
                            self._aloud.begin(answer.item_id, style, at)
                    answer.text += part
                    if SENTENCE_ENDS.search(answer.text[-8:]):
                        answer.sentence_over.set()
                    else:
                        answer.sentence_over.clear()
                    if aloud:
                        self._aloud.add(answer.item_id, part)
                    await self._send(
                        f"response.{'output_audio_transcript' if aloud else 'output_text'}.delta",
                        **answer.at(answer.text_at),
                        item_id=answer.item_id,
                        content_index=0,
                        delta=part,
                    )
                    if answer.sentence_over.is_set():  # what waits for this stops it before the next word
                        await asyncio.sleep(0)
                case Piece():
                    seen = part.name not in (LOOK, *reporting)  # that may be nothing new
                    # `_checked` may leave out what the model writes for a function without arguments, and sees to it that
                    # a call of a function that it wasn't given is not passed on.
                    known = any(part.name == tool["name"] != WAIT for tool in tools)
                    if seen and known and part.name not in plain and not ready.gave(part.call):
                        await self._add_to_call(answer, answer.call_id(part.call), part.name, part.arguments)
                    for i, call in ready.after(part):
                        if call["name"] in (WAIT, LOOK, *reporting):
                            continue
                        try:
                            call = {"call_id": answer.call_id(i)} | _checked(call, tools)
                        except WrongCall:  # what comes of it is decided at the end
                            ready.stop()
                            break
                        await _unbroken(self._release(answer, call))
                case Usage():
                    answer.usage = (answer.usage or Usage()) + part
                    self.used += part
                    self._last = part
                case _:
                    calls = part if answer.options.parallel else part[:1]
        released = {call["call_id"] for call in answer.released}
        kept = {answer.call_id(i) for i in range(len(calls))} | released
        if left := [id for id in answer.begun if id not in kept]:  # a model that repeated its call
            await self._break_off(answer, [answer.begun.pop(id) for id in left])
        answer.calls = answer.released + [
            {"call_id": answer.call_id(i)} | _checked(call, [*tools, WAIT_TOOL])
            for i, call in enumerate(calls)
            if answer.call_id(i) not in released
        ]
        if [call["name"] for call in answer.calls] == [LOOK]:
            answer.so = json.loads(answer.calls[0]["arguments"])
        answer.calls = [told for call in answer.calls for told in _told(call)]
        metrics.time("openpersist_answer_seconds", time.monotonic() - started, model=self.model)

    async def _keep(self, answer: Answer, calls: list[dict], status: str) -> None:
        """Makes an answer part of the conversation, saved before anyone is told to act on it."""
        reply = {"id": answer.item_id, "said": answer.said, "text": answer.text, "calls": calls}
        self._now = None
        self._finished = answer.early and not self._growing  # they stopped speaking while it wrote the call
        words = {"id": self._growing[0].item_id, "text": self._last_words} if self._last_words else None
        self._add_said(answer.said, answer.frames)
        self._add_reply(
            answer.item_id,
            answer.text,
            calls,
            "completed" if status == "completed" else "incomplete",
            answer.options.aloud,
        )
        self._waits_for = []
        if self._frame in answer.frames:
            self._frame = None
        if words:  # what it acted on, in case the service stops before all of it is written down
            await self._save("heard", words)
        await self._save("reply", reply | {"aloud": True} if answer.options.aloud else reply)

    def _in_words(self, recording: Part) -> str:
        """What stands for a recording that is no longer in the prompt."""
        return self._heard.get(recording.item_id) or FORGOTTEN["input_audio"]

    def _forget(self, count: int) -> bool:
        """Drops about this many of the oldest turns, but not the last answer and what came of it. The user's words
        stay for longer. False if there is nothing left to drop."""
        answers = [i for i, message in enumerate(self._history) if message["role"] == "assistant"]
        start = min(max(1, count), answers[-1] if answers else len(self._history))
        while start < len(self._history) and self._history[start]["role"] == "tool":
            start += 1  # a result can't stand without its call
        if not start:
            some, self._earlier = bool(self._earlier), []
            return some
        dropped, self._history = self._history[:start], self._history[start:]
        said = [part for message in dropped if message["role"] == "user" for part in message["content"]]
        # What was spoken stays as its words. A recording can have several parts, which share them.
        said = [
            _words(self._in_words(part)) if part["type"] == "input_audio" else part
            for part, after in zip_longest(said, said[1:])
            if part["type"] != "input_audio" or after is None or after.item_id != part.item_id
        ]
        self._earlier += [
            part
            for part in said
            if part["type"] == "text" and part["text"] not in (OLD_FRAME, GOES_ON, *FORGOTTEN.values())
        ]
        self._fewer_words()
        return True

    def _fewer_words(self) -> None:
        """Drops what the user said long ago when it is too much. OpenDive writes something beside every result, and after
        20 steps that had pushed out the request itself. So that goes first, and the first thing that was said last."""
        letters = sum(len(part["text"]) for part in self._earlier)
        if len(self._earlier) <= KEEP_WORDS and letters <= KEEP_LETTERS:
            return
        newest = {part["text"]: part for part in self._earlier}  # of those that say the same
        self._earlier = [part for part in self._earlier if newest[part["text"]] is part]
        letters, left = sum(map(len, newest)), len(newest)
        beside = [part for part in self._earlier if part.beside_result]
        others = [part for part in self._earlier if not part.beside_result]
        gone = set()
        for part in beside + others[1:]:
            if left <= 1 or left <= KEEP_WORDS and letters <= KEEP_LETTERS:
                break
            gone.add(id(part))
            letters, left = letters - len(part["text"]), left - 1
        self._earlier = [part for part in self._earlier if id(part) not in gone]

    def _trim(self, new_frame: bool) -> None:
        """Drops old frames, recordings and turns, several at once so that the prompt's start changes rarely."""
        if len(self._history) > MAX_ITEMS:
            self._forget(len(self._history) - KEEP_ITEMS)
        elif self.engine.context and self._last.input + self._last.output > FULL * self.engine.context:
            self._forget(len(self._history) // 2)
        self._last = Usage()  # until the next answer says how long the prompt is now
        turns = [m["content"] for m in self._history if m["role"] == "user"] + [self._said]
        # Frames from before the last request go: with them, Gemma 4 12B pressed where things used to be. Those since
        # then stay, as they show what its own steps changed. With only the newest, it went on pressing when it was done.
        # An app can ask for fewer. With only the newest, Gemma 4 12B hit a button that moved 412 of 412 times, and with
        # six 71 of 144. But it no longer knew a number from an earlier page, and made one up.
        room = min(self.options.screens or self.max_frames, self.max_frames - _count(turns, "image_url"))
        steps = max(1, min(STEPS, room))
        asked = max((i for i, turn in enumerate(turns) if any(map(_is_asked, turn))), default=0)
        _drop(
            turns[:asked],
            "frame",
            0 if new_frame or _count(turns[asked:], "frame") else 1,
            lambda _: OLD_FRAME,
        )
        # Without one, all that came after it has to be read again. In a game, an RTX 4080 read three
        # small pictures at each step, and took 0.21 s for that. So several go at once, when there is no room for another.
        if _count(turns[asked:], "frame") + new_frame > max(1, room):
            _drop(turns[asked:], "frame", steps - new_frame, lambda _: OLD_FRAME)
        frames = _count(turns, "frame") + new_frame  # the model server's limit on images counts these too
        if _count(turns, "image_url") + frames > self.max_frames:
            _drop(turns, "image_url", max(0, self.keep_frames - frames), lambda _: FORGOTTEN["image_url"])
        if _count(turns, "input_audio") > MAX_CLIPS:
            _drop(turns, "input_audio", KEEP_CLIPS, self._in_words)


def _is_asked(part: dict) -> bool:
    """Whether this is something that the user said, and not the screen."""
    return not isinstance(part, Frame) and part.get("text") != OLD_FRAME


def _count(turns: list[list[dict]], type: str) -> int:
    return sum(_kind(part) == type for turn in turns for part in turn)


def _kind(part: dict) -> str:
    return "frame" if isinstance(part, Frame) else part["type"]


def _drop(turns: list[list[dict]], type: str, keep: int, in_words: Callable[[dict], str]) -> None:
    """Replaces all but the last `keep` parts of this kind with words."""
    places = [(turn, i) for turn in turns for i, part in enumerate(turn) if _kind(part) == type]
    for turn, i in places[: max(0, len(places) - keep)]:
        turn[i] = _words(in_words(turn[i]), turn[i].item_id)


def _id(kind: str) -> str:
    # At most 32 characters, as at OpenAI. LiveKit's client changes longer ones, and then no result finds its call.
    return f"{kind}_{uuid.uuid4().hex[:20]}"


def _message(id: str, status: str, text: str = "", aloud: bool = False) -> dict:
    part = {"type": "output_audio", "transcript": text} if aloud else {"type": "output_text", "text": text}
    content = [part] if text else []
    return {"id": id, "type": "message", "role": "assistant", "status": status, "content": content}


def picture_id(url: str) -> str:
    """Tells a client which of its pictures an answer is about. client/session.py makes the same."""
    return hashlib.sha256(url.encode()).hexdigest()[:16]


def _bare_picture(message: str | bytes) -> dict | None:
    """The event that a picture stands for which came as it is, and not as base64 in JSON."""
    if isinstance(message, bytes):
        for kind, start in (("jpeg", b"\xff\xd8\xff"), ("png", b"\x89PNG\r\n\x1a\n")):
            if message.startswith(start):
                url = f"data:image/{kind};base64,{base64.b64encode(message).decode()}"
                return {"type": "input_image_buffer.append", "image": url}
    return None


def _image(url) -> dict:
    if isinstance(url, str) and (
        kind := next((k for k, start in BARE.items() if url.startswith(start)), None)
    ):
        url = f"data:{kind};base64,{url}"  # as Qwen's live models want it
    if not isinstance(url, str) or not url.startswith(("data:image/jpeg;base64,", "data:image/png;base64,")):
        raise BadEvent("an image must be a JPEG or PNG data URL")
    if len(url) > MAX_IMAGE_CHARS:
        raise BadEvent("the image is too large")
    return Part(type="image_url", image_url={"url": url})


def _recording(wav: bytes) -> Part:
    return Part(type="input_audio", input_audio={"data": base64.b64encode(wav).decode(), "format": "wav"})


def _seconds(recording: Part) -> float:
    with wave.open(io.BytesIO(base64.b64decode(recording["input_audio"]["data"]))) as file:
        return file.getnframes() / file.getframerate()


def _words(text: str, item_id: str = "") -> Part:
    part = Part(type="text", text=text)
    part.item_id = item_id
    return part


def _whole(item_id: str, **message) -> Part:
    message = Part(message)
    message.item_id = item_id
    return message


def _user_item(id: str, content: list[dict]) -> dict:
    return {"id": id, "type": "message", "role": "user", "status": "completed", "content": content}


def _typed(texts: list[str]) -> list[dict]:
    return [{"type": "input_text", "text": text} for text in texts]


def _told_to_model(call: dict) -> dict:
    function = {"name": call["name"], "arguments": call["arguments"]}
    return {"id": call["call_id"], "type": "function", "function": function}


def _call_item(call: dict) -> dict:
    """Its id comes from the call's own, so that it is the same after a restart."""
    id = call["call_id"].replace("call_", "item_", 1)
    return {"id": id, "type": "function_call", "status": "completed", **call}


def _result_item(id: str, call_id: str, output: str) -> dict:
    status = "completed"
    return {"id": id, "type": "function_call_output", "status": status, "call_id": call_id, "output": output}


def _text_of(content: list, type: str) -> str:
    texts = [part.get("text") for part in content if isinstance(part, dict) and part.get("type") == type]
    if len(texts) < len(content) or not all(isinstance(text, str) and text.strip() for text in texts):
        raise BadEvent(f"content must be {type} here")
    if len(text := "\n".join(texts)) > MAX_TEXT_CHARS:
        raise BadEvent(f"a message must have at most {MAX_TEXT_CHARS} characters")
    return text


BARE = {"image/jpeg": "/9j/", "image/png": "iVBORw0KGgo"}  # how these begin in base64


def _unknown(asked: dict, where: str, known: set[str]) -> list[str]:
    """The names of settings that we don't have. One that is null asks for nothing."""
    return [
        f"{where}{str(name)[:80]}" for name, value in asked.items() if value is not None and name not in known
    ]


async def _unbroken(work) -> None:
    """Whoever stops the answer waits until this is done, so that a call is either given out and saved, or neither."""
    task = asyncio.ensure_future(work)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


def _checked(call: dict, tools: list[dict]) -> dict:
    """The model server should already keep calls to their schema. Nothing else may reach the developer."""
    name = call["name"]
    tool = next((tool for tool in tools if tool["name"] == name), None)
    if tool is None:
        raise WrongCall(f"the model called a tool that it was not given: {name[:80]!r}")
    if _takes_nothing(tool):  # Nemotron 3.5 gives it what the call beside it takes, and others empty lines
        return {"name": name, "arguments": "{}"}
    try:
        arguments = json.loads(call["arguments"] or "{}")
    except ValueError as e:
        raise WrongCall(f"the model called {name} with arguments that are not JSON") from e
    if NEXT_CALL.search(
        call["arguments"]
    ):  # Ministral 3 forgot to end a text, and Freefall typed all of this
        raise WrongCall(f"the arguments of {name} hold another call, because a quotation mark is missing")
    if wrong := next(Draft202012Validator(tool["parameters"]).iter_errors(arguments), None):
        raise WrongCall(f"the model called {name} with wrong arguments: {_rule(wrong)}")
    return {"name": name, "arguments": call["arguments"] or "{}"}  # as written, which is what the client saw


def _rule(wrong: ValidationError) -> str:
    """What is wrong, in few words. Gemma 4 12B put four clicks into a list for one, and the message was cut off after the
    clicks, before the rule that they broke. So it did the same again."""
    if len(wrong.message) <= 200:
        return wrong.message
    return f"{wrong.json_path[2:] or 'they'} must keep to {json.dumps({wrong.validator: wrong.validator_value})[:200]}"


def _takes(tool: dict) -> bool:
    return bool(tool["parameters"].get("properties"))


def _takes_nothing(tool: dict) -> bool:
    """Whether a function has no arguments at all, so that it is clear what a call of it means."""
    about = {name for name, value in tool["parameters"].items() if value}
    return about <= {"type", "title", "description", "$schema"}


def _told(call: dict) -> list[dict]:
    """What the model said is so, as calls of the functions that report it."""
    if call["name"] != LOOK:
        return [call]
    so = [name for name, value in json.loads(call["arguments"]).items() if value]
    calls = [{"call_id": _id("call"), "name": name, "arguments": "{}"} for name in so]
    return calls or [{"call_id": call["call_id"], "name": WAIT, "arguments": "{}"}]


def _report(name: str) -> str:
    return _what({"name": name, "arguments": "{}"}, {})


def _pixels(frame: dict) -> np.ndarray | None:
    try:
        return read(base64.b64decode(frame["image_url"]["url"].partition(",")[2]))
    except (OSError, ValueError):  # the model server may still be able to read it
        return None


def _same(a: dict, b: dict) -> bool:
    """Whether two screens show the same. A text cursor may blink, as it does in MiniSkydive's own window."""
    if a["image_url"]["url"] == b["image_url"]["url"]:
        return True
    one, other = _grey(a), _grey(b)
    if one is None or other is None:
        return False
    rows, columns = np.nonzero(np.abs(one - other) > 25)
    return bool(not len(rows) or np.ptp(columns) < 2 and np.ptp(rows) < 25)


def _grey(picture: dict, size: tuple[int, int] = (720, 450)) -> np.ndarray | None:
    try:
        with Image.open(io.BytesIO(base64.b64decode(picture["image_url"]["url"].partition(",")[2]))) as image:
            image.draft("L", (size[0] * 4, size[1] * 4))
            return np.asarray(image.convert("L").resize(size, Image.Resampling.BOX), dtype=np.int16)
    except (OSError, ValueError):
        return None


def _what(call: dict, tool: dict) -> str:
    """What a call reports. Arguments in the model's own words don't count, because they differ at each look."""
    known = tool.get("parameters", {}).get("properties", {})
    fixed = {
        name: value
        for name, value in json.loads(call["arguments"]).items()
        if "enum" in known.get(name, {}) or type(value) is bool
    }
    return json.dumps([call["name"], fixed], sort_keys=True)


def _dict(value, name: str) -> dict:
    if not isinstance(value, dict):
        raise BadEvent(f"{name} must be a JSON object")
    return value


def _tool(tool) -> dict:
    tool = _dict(tool, "a tool")
    name, description = tool.get("name"), tool.get("description", "")
    parameters = tool.get("parameters", {"type": "object", "properties": {}})
    if tool.get("type") != "function" or not isinstance(name, str) or not re.fullmatch(r"[\w-]{1,64}", name):
        raise BadEvent('a tool needs "type": "function" and a name of letters, digits, _ and -')
    if name in (WAIT, LOOK):
        raise BadEvent(f"{name} is built in; give your tool another name")
    if not isinstance(description, str) or not isinstance(parameters, dict):
        raise BadEvent(f"the description of {name} must be text, and its parameters a JSON Schema")
    if type(once := tool.get("once") or False) is not bool:
        raise BadEvent(f"once of {name} must be true or false")
    try:
        Draft202012Validator.check_schema(parameters)
    except SchemaError as e:
        raise BadEvent(f"the parameters of {name} are not a JSON Schema: {e.message[:200]}") from e
    return {"name": name, "description": description, "parameters": parameters} | (
        {"once": True} if once else {}
    )


def _choice(choice, tools: dict) -> str | dict:
    if choice in ("auto", "none", "required"):
        return choice
    match choice:
        case {"type": "function", "name": str(name)} if name in tools:
            return {"type": "function", "name": name}
    raise BadEvent('tool_choice must be "auto", "none", "required" or one of the tools')


def _listening(settings: dict, now: Ear, turns: dict, ignored: list[str]) -> tuple[Ear, dict]:
    """How to listen from now on. The same ear is kept if nothing about it changes, with what it has heard."""
    rate, silence, threshold, lead = now.rate, now.silence_ms, now.threshold, now.lead_ms
    if settings.get("format") is not None:
        form = _dict(settings["format"], "audio.input.format")
        rate = form.get("rate", 24_000)
        if (
            form.get("type") != "audio/pcm"
            or type(rate) is not int
            or rate not in (8_000, 16_000, 24_000, 48_000)
        ):
            raise BadEvent("audio must be audio/pcm at a rate of 8000, 16000, 24000 or 48000")
    if "turn_detection" in settings:
        asked, silence = settings["turn_detection"], None
        if asked is not None:
            silence = _dict(asked, "turn_detection").get("silence_duration_ms") or 500
            threshold, lead = asked.get("threshold"), asked.get("prefix_padding_ms")
            threshold, lead = 0.5 if threshold is None else threshold, LEAD_MS if lead is None else lead
            if type(silence) is not int or not 100 <= silence <= 5_000:
                raise BadEvent("turn_detection must be null, or server_vad with 100 to 5000 ms of silence")
            if type(threshold) not in (int, float) or not 0 < threshold < 1:
                raise BadEvent("threshold must be between 0 and 1")
            if type(lead) is not int or not 0 <= lead <= 2_000:
                raise BadEvent("prefix_padding_ms must be 0 to 2000")
            if asked.get("type") != "server_vad":  # it says in the answer that it is server_vad
                semantic = asked.get("type") == "semantic_vad"
                other = f"turn_detection of type {str(asked.get('type'))[:80]}, so it is server_vad"
                ignored.append(SEMANTIC if semantic else other)
            ignored += _unknown(asked, "audio.input.turn_detection.", KNOWN_TURNS)
            turns = {name: asked.get(name, default) for name, default in TURNS.items()}
            if not all(type(value) is bool for value in turns.values()):
                raise BadEvent(f"{' and '.join(turns)} must be true or false")
            if (early := asked.get(EARLY)) is not None:
                if type(early) is not int or not 100 <= early <= 5_000:
                    raise BadEvent(f"{EARLY} must be 100 to 5000, or null")
                if not turns["create_response"]:
                    raise BadEvent(
                        f"{EARLY} needs create_response, because the rest is answered after the speech"
                    )
                turns[EARLY] = early
    if (rate, silence, threshold, lead) == (now.rate, now.silence_ms, now.threshold, now.lead_ms):
        return now, turns
    ear = Ear(rate, silence, threshold, lead)
    ear.heard_ms = now.heard_ms
    return ear, turns
