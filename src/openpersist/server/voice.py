"""Says the model's answers aloud, inside this service and without a graphics card, whichever model it is.

Pokka works, and any voice of Supertonic that `sherpa-onnx` can load. In the file that MODELS names:

    [aloud]
    engine = "pokka"           # or "sherpa-onnx-voice"
    folder = "/models/pokka-mini-q8"

    [gemma-4-12b]
    voice = "aloud"

It speaks sentence by sentence while the model is still writing, and remembers which word it said when. So if someone
talks over it, the model can be told how much of its answer they have heard.
"""

import asyncio
import base64
import os
import re
import threading
from collections import deque
from collections.abc import Awaitable, Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from openpersist.server.engine import EngineError, ModelServer
from openpersist.server.words import Resampler

RATE = 24_000  # of the sound that clients get, as at OpenAI
VOICES = ("F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5")  # in the order of the file
LANGUAGES = {
    *("ar", "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hi", "hr", "hu", "id", "it"),
    *("ja", "ko", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi"),
}
# The voices of Pokka that these names stand for, and how they speak English
POKKA = {
    "F1": ("en-us-f", "en-US"),
    "F2": ("en-us-f2", "en-US"),
    "F3": ("en-gb-f", "en-GB"),
    "F4": ("en-intl-f", "en-US"),
    "F5": ("es", "en-US"),
    "M1": ("en-us-m", "en-US"),
    "M2": ("en-us-m2", "en-US"),
    "M3": ("en-gb-m", "en-GB"),
    "M4": ("en-gb-m2", "en-GB"),
    "M5": ("en-au-m", "en-AU"),
}
# Of Pokka Mini. It also speaks Japanese, with a package that we don't bring.
POKKA_SPEAKS = {"ar", "cs", "de", "en", "es", "fa", "fr", "hi", "it", "ko", "pt", "ru", "uk", "zh"}
THREADS = 2  # for one sentence; with 4 it took as long
AT_ONCE = max(1, min(4, (os.cpu_count() or 1) // 2))  # sentences, of different sessions
STEPS = 5  # with 2 words blur, and with 8 it takes half as long again and is understood as well
PIECE = RATE  # bytes of sound in one event: half a second
# The model puts half a second of silence around whatever it says. Most of that would only be a later answer.
QUIET = 0.02  # how loud silence is at most, of 1
BEFORE, BEHIND = 0.03, 0.18  # seconds of it that stay
FIRST = (
    24  # letters after which the first piece of an answer may also end at a comma, so that it is heard sooner
)
LONGEST = 300  # letters in one piece
KEPT = 20  # items whose timing is remembered
ENDS = re.compile(r"[.!?…]+[\"'”’)\]*_]*(?=\s)|[:;](?=\s)|\n+|[。！？]")
COMMA = re.compile(r"[,–—](?=\s)|[，、]")
# After these, a dot ends no sentence: "Dr. Lee", "1. Open it", "J. Smith".
NO_END = re.compile(r"(?:^|\s)(?:Mr|Mrs|Ms|Dr|Prof|St|No|vs|etc|e\.g|i\.e|z\.B|bzw|\d{1,3}|[A-Z])\.$")
LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
MARKS = re.compile(r"[*_`#~|<>]+|^\s*[-•]\s+|[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]", re.MULTILINE)


class Voice(ModelServer):
    """Only speaks. Clients can't pick it."""

    settings: ClassVar[dict[str, type]] = {"folder": str, "threads": int, "at_once": int}
    picked = needs_url = False
    separates_customers = True  # it keeps nothing
    calls_tools = False
    voices = VOICES

    def __init__(
        self,
        url: str,
        model: str,
        *about,
        folder: str = "",
        threads: int = THREADS,
        at_once: int = AT_ONCE,
        speaker=None,
        get: Callable[[], Path] | None = None,
    ):
        """With `get`, the folder still has to be brought here. It is called on a thread of its own."""
        super().__init__(url, model)
        self._speaker: Future = Future()
        if get:
            threading.Thread(target=self._bring, args=(get, threads), daemon=True).start()
        else:
            self._speaker.set_result(speaker or _load(Path(folder), threads))
        self._pool = ThreadPoolExecutor(at_once, "voice")

    def _bring(self, get: Callable[[], Path], threads: int) -> None:
        try:
            self._speaker.set_result(_load(get(), threads))
        except Exception as e:  # noqa: BLE001 - whatever it is, the sessions have to hear of it
            self._speaker.set_exception(EngineError(str(e) or type(e).__name__))

    async def loaded(self) -> None:
        """Waits until it can speak. Raises EngineError if it never will."""
        coming = asyncio.wrap_future(self._speaker)
        coming.add_done_callback(lambda it: it.cancelled() or it.exception())
        await asyncio.wait([coming])  # which, if it is cancelled, leaves the other alone
        coming.result()

    async def say(self, text: str, voice: str, language: str = "", speed: float = 1) -> bytes:
        """The sound of one sentence, 16-bit and mono."""
        await self.loaded()
        try:
            return await asyncio.get_running_loop().run_in_executor(
                self._pool, self._say, text, voice, language, speed
            )
        except (ImportError, RuntimeError, ValueError) as e:
            raise EngineError(f"the answer could not be said aloud: {e}") from e

    def _say(self, text: str, voice: str, language: str, speed: float) -> bytes:
        import numpy

        samples, rate = self._speaker.result()(text, VOICES.index(voice), language, speed)
        samples = numpy.asarray(samples, dtype=numpy.float32)
        loud = numpy.flatnonzero(abs(samples) > QUIET)
        if not len(loud):
            return b""
        samples = samples[max(0, loud[0] - int(BEFORE * rate)) : loud[-1] + int(BEHIND * rate)]
        if rate != RATE:
            samples = Resampler(rate, RATE)(numpy.concatenate([samples, numpy.zeros(rate // 50, "float32")]))
        return (samples.clip(-1, 1) * 32767).astype(numpy.int16).tobytes()

    async def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
        await super().close()


@dataclass
class Style:
    voice: str = VOICES[0]
    speed: float = 1
    language: str = ""


@dataclass
class Spoken:
    """One item of an answer, and when each part of it is heard."""

    id: str
    style: Style
    at: dict  # what the events about it say of where it belongs
    text: str = ""
    taken: int = 0  # letters of it that were passed on to be said
    parts: list[tuple[int, int, float, float]] = field(
        default_factory=list
    )  # letters and milliseconds, from and to
    ms: float = 0  # how long it is so far

    def next(self, all: bool = False) -> tuple[int, int] | None:
        """From where to where the next piece goes that can be said, if there is one."""
        rest, at = self.text[self.taken :], 0
        for end in ENDS.finditer(rest):
            if NO_END.search(rest[: end.end()]) or not end.end() - at:
                continue
            return self._take(end.end())
        if not self.taken or len(rest) > LONGEST:
            for end in COMMA.finditer(rest):
                if end.end() >= FIRST:
                    return self._take(end.end())
        if len(rest) > LONGEST and (space := rest.rfind(" ", 0, LONGEST)) > 0:
            return self._take(space)
        return self._take(len(rest)) if all and rest else None

    def _take(self, letters: int) -> tuple[int, int]:
        began, self.taken = self.taken, self.taken + letters
        return began, self.taken

    def said(self, begin: int, end: int, ms: float) -> None:
        self.parts.append((begin, end, self.ms, self.ms + ms))
        self.ms += ms

    def heard(self, ms: float) -> int:
        """How many letters were heard by then, to the end of a word."""
        letters = 0
        for begin, end, since, until in self.parts:
            if ms >= until:
                letters = end
                continue
            if ms > since:
                near = begin + round((end - begin) * (ms - since) / (until - since))
                letters = max(letters, self.text.rfind(" ", begin, near + 1), begin)
            break
        return letters


class Aloud:
    """What one session says, one sentence after the other."""

    def __init__(self, voice: Voice, send: Callable[..., Awaitable[None]]):
        self._voice, self._send = voice, send
        self._items: dict[str, Spoken] = {}
        self._waiting: deque[tuple[Spoken, int, int] | Callable[[], Awaitable[None]]] = deque()
        self._more, self._idle = asyncio.Event(), asyncio.Event()
        self._idle.set()
        self._stops = 0  # how often it was told to stop
        self._newest_then: str | None = None  # the last item when words were last taken in
        self.problem = ""  # why it can't speak, until that was told

    async def run(self) -> None:
        while True:
            await self._more.wait()
            while self._waiting:
                match self._waiting.popleft():
                    case (item, begin, end):
                        await self._say(item, begin, end)
                    case then:
                        await then()
            self._more.clear()
            self._idle.set()

    def knows(self, id) -> bool:
        return id in self._items

    def last(self) -> tuple[str | None, float]:
        """The last item that something was sent of, and how long that is."""
        return next(((i, item.ms) for i, item in reversed(self._items.items()) if item.ms), (None, 0))

    def cut_all(self) -> list[tuple[str, str, str]]:
        return self.cut(next(iter(self._items)), 0) if self._items else []

    def begin(self, id: str, style: Style, at: dict) -> None:
        self._items[id] = Spoken(id, style, at)
        while len(self._items) > KEPT:
            del self._items[next(iter(self._items))]

    def add(self, id: str, text: str) -> None:
        item = self._items[id]
        item.text += text
        while piece := item.next():
            self._put((item, *piece))

    def end(self, id: str, then: Callable[[], Awaitable[None]]) -> None:
        """Nothing more comes for this one. `then` is called once all of it was sent."""
        item = self._items[id]
        while piece := item.next(all=True):
            self._put((item, *piece))
        self._put(then)

    async def finished(self) -> None:
        """Waits until everything was sent."""
        await self._idle.wait()

    def stop(self) -> bool:
        """Says nothing more of what is waiting. False if nothing was."""
        busy = not self._idle.is_set()
        self._stops += 1
        self._waiting = deque(it for it in self._waiting if not isinstance(it, tuple))
        for item in self._items.values():
            item.taken = len(item.text)
        return busy

    def interrupted(self) -> None:
        """Someone's words count now. What is begun from here on answers them."""
        self._newest_then = next(reversed(self._items), None)

    def cut(self, id: str, ms: float, later: bool = True) -> list[tuple[str, str, str]] | None:
        """Someone heard this item only for so long, and nothing of what comes after it. Gives for each of these its id,
        what was heard of it, and what was not. None if nobody remembers it."""
        if id not in self._items:
            return None
        ids, cut = list(self._items), []
        until = ids.index(self._newest_then) + 1 if self._newest_then in ids else len(ids)
        for i in ids[ids.index(id) : max(until, ids.index(id) + 1)] if later else [id]:
            item = self._items[i]
            letters = item.heard(ms) if i == id else 0
            cut.append((i, item.text[:letters].rstrip(), item.text[letters:].strip()))
            item.text, item.taken = item.text[:letters], letters
            item.parts = [(0, letters, 0, 0)]  # what was heard stays heard, also when someone speaks again
        return cut

    def _put(self, what) -> None:
        self._waiting.append(what)
        self._idle.clear()
        self._more.set()

    async def _say(self, item: Spoken, begin: int, end: int) -> None:
        text = plain(item.text[begin:end])
        if not re.search(r"\w", text):
            return item.said(begin, end, 0)
        stops, style = self._stops, item.style
        try:
            pcm = await self._voice.say(text, style.voice, style.language, style.speed)
        except EngineError as e:
            self.problem = self.problem or str(e)
            return item.said(begin, end, 0)
        if stops != self._stops:
            return None
        item.said(begin, end, len(pcm) / 2 / RATE * 1000)
        for at in range(0, len(pcm), PIECE):
            delta = base64.b64encode(pcm[at : at + PIECE]).decode()
            await self._send("response.output_audio.delta", **item.at, delta=delta)


def plain(text: str) -> str:
    """Without what is only there to be looked at."""
    return re.sub(r"\s+", " ", MARKS.sub(" ", LINK.sub(r"\1", text))).strip()


def _load(folder: Path, threads: int):
    if pokka := next(folder.glob("**/frontend-pin.json"), None):
        return _load_pokka(pokka.parent)
    try:
        import sherpa_onnx as s
    except ImportError as e:
        raise ValueError("speaking needs more here: pip install sherpa-onnx numpy") from e

    def file(name: str) -> str:
        found = sorted(folder.glob(name), key=lambda file: "int8" not in file.name)
        if not found:
            raise ValueError(f"{folder} has no {name}; give the folder of Supertonic for sherpa-onnx")
        return str(found[0])

    model = s.OfflineTtsSupertonicModelConfig(
        duration_predictor=file("duration_predictor*.onnx"),
        text_encoder=file("text_encoder*.onnx"),
        vector_estimator=file("vector_estimator*.onnx"),
        vocoder=file("vocoder*.onnx"),
        tts_json=file("tts.json"),
        unicode_indexer=file("unicode_indexer.bin"),
        voice_style=file("voice.bin"),
    )
    speaker = s.OfflineTts(
        s.OfflineTtsConfig(model=s.OfflineTtsModelConfig(supertonic=model, num_threads=threads))
    )

    def say(text: str, voice: int, language: str, speed: float):
        asked = s.GenerationConfig()
        asked.num_steps, asked.sid, asked.speed = STEPS, voice, speed
        language = language.split("-")[0].lower()
        asked.extra = {"lang": language if language in LANGUAGES else "na"}  # "na": it finds out by itself
        sound = speaker.generate(text, asked)
        return sound.samples, sound.sample_rate

    return say


def _load_pokka(folder: Path):
    try:
        from pokka import PokkaTTS
    except ImportError as e:
        raise ValueError("speaking needs more here: pip install pokka-tts") from e
    speaker = PokkaTTS.from_pretrained(folder, backend="cpu")  # the graphics card is the model's

    def say(text: str, voice: int, language: str, speed: float):
        language = language.split("-")[0].lower()
        if language and language not in POKKA_SPEAKS:
            raise ValueError(
                f"this voice doesn't speak {language!r}; `openpersist up --voice supertonic-3` may"
            )
        name, variety = POKKA[VOICES[voice]]
        about = {"variety": variety} if language == "en" else {}
        samples, _ = speaker.generate(text, language or "auto", voice=name, **about)
        return stretched(samples, speed), speaker.SAMPLE_RATE

    return say


def stretched(samples, speed: float):
    """As fast as asked, and not higher or lower for it: pieces of 40 ms, laid over each other where they fit best."""
    import numpy

    size, half, near = 960, 480, 240
    samples = numpy.asarray(samples, dtype=numpy.float32)
    if speed == 1 or len(samples) < 2 * size:
        return samples
    window = numpy.hanning(size + 1)[:size].astype(numpy.float32)
    pieces = int(len(samples) / speed / half)
    padded = numpy.concatenate([samples, numpy.zeros(size + half + 2 * near, "float32")])
    out, at = numpy.zeros((pieces + 1) * half, "float32"), 0
    for n in range(pieces):
        if n:
            follows = padded[at + half : at + half + size]  # what would come next by itself
            begin = max(0, min(round(n * half * speed), len(samples)) - near)
            fits = numpy.correlate(padded[begin : begin + size + 2 * near], follows, "valid")
            at = begin + int(fits.argmax())
        out[n * half : n * half + size] += padded[at : at + size] * window
    return out
