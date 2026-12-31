"""Writes speech down while it is being spoken, inside this service and without a graphics card.

Any model that `sherpa-onnx` can stream works, such as NVIDIA's Nemotron 3.5 ASR. In the file that MODELS names:

    [speech]
    engine = "sherpa-onnx"
    folder = "/models/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11"

    [gemma-4-12b]
    ears = "speech"

TinyASR is the small alternative, with the engine "tinyasr"; see tiny.py.

The words are there when someone stops speaking, so an answer doesn't wait for them, and no sound is sent anywhere.
"""

import asyncio
import base64
import io
import math
import os
import threading
import wave
from collections.abc import Awaitable, Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import ClassVar

from openpersist.server import tiny
from openpersist.server.engine import EngineError, ModelServer, Reply, Unavailable

# With one thread for each piece of sound, eight people could speak at once on a PC with 14 cores.
THREADS = 1
AT_ONCE = min(8, os.cpu_count() or 1)  # pieces of sound
RATE = 16_000  # what the speech models take
LEAD = (
    0.2  # seconds of silence before the first word; without any, a model for many languages drops that word
)
TAIL = 1.0  # seconds of silence after the last word; with 0.6, the end of it was often missing
# Seconds of a pause after which it is taken to be the end. The silence behind it is then made up, and the words are there
# before the pause is long enough to count.
MAYBE_OVER = 0.2
AGAIN = 0.3  # seconds of real sound that are heard again if it was not, because a word begins softly


class Words(ModelServer):
    """Only writes speech down. Clients can't pick it."""

    settings: ClassVar[dict[str, type]] = {"folder": str, "threads": int, "at_once": int}
    picked = needs_url = False
    separates_customers = True  # it keeps nothing between two recordings
    calls_tools = False
    # Whether the speech model reads the last sentence again in a pause, instead of made-up silence behind it.
    sums_up = False

    def __init__(
        self,
        url: str,
        model: str,
        *about,
        folder: str = "",
        threads: int = THREADS,
        at_once: int = AT_ONCE,
        recognizer=None,
        get: Callable[[], Path] | None = None,
    ):
        """With `get`, the folder still has to be brought here. It is called on a thread of its own."""
        super().__init__(url, model)
        self._recognizer: Future = Future()
        if get:
            threading.Thread(target=self._bring, args=(get, threads, at_once), daemon=True).start()
        else:
            self._recognizer.set_result(recognizer or self._load(Path(folder), threads, at_once))
        self._pool = ThreadPoolExecutor(at_once, "words")

    def _load(self, folder: Path, threads: int, at_once: int):
        return _load(folder, threads)

    def _bring(self, get: Callable[[], Path], threads: int, at_once: int) -> None:
        try:
            self._recognizer.set_result(self._load(get(), threads, at_once))
        except Exception as e:  # noqa: BLE001 - whatever it is, the sessions have to hear of it
            self._recognizer.set_exception(EngineError(str(e) or type(e).__name__))

    async def loaded(self) -> None:
        """Waits until it can write. Raises EngineError if it never will."""
        coming = asyncio.wrap_future(self._recognizer)
        coming.add_done_callback(
            lambda it: it.cancelled() or it.exception()
        )  # nobody may be left to hear of it
        await asyncio.wait([coming])  # which, if it is cancelled, leaves the other alone
        coming.result()

    def follow(
        self, rate: int, on_words: Callable[[str], Awaitable[None]] | None = None, language: str = ""
    ) -> "Following":
        """`language` such as "de" helps a model that knows several. Without it, the model finds out by itself."""
        return Following(self._recognizer, self._pool, rate, on_words, language, self.sums_up)

    async def write_down(self, recordings: list[dict], customer: str = "", session: str = "") -> Reply:
        words = []
        for recording in recordings:
            with wave.open(io.BytesIO(base64.b64decode(recording["input_audio"]["data"]))) as file:
                following = self.follow(file.getframerate())
                following.hear(file.readframes(file.getnframes()))
            following.end()
            words.append(await following.now())
        return Reply(" ".join(filter(None, words)))

    async def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
        await super().close()


class TinyWords(Words):
    """The same with TinyASR, from a folder with its files. It has to know the language: this one, if the app names
    none that it knows."""

    settings: ClassVar[dict[str, type]] = {"folder": str, "language": str, "at_once": int}
    sums_up = True

    def __init__(self, *about, language: str = "", **more):
        self._language = language
        super().__init__(*about, **more)

    def _load(self, folder: Path, threads: int, at_once: int):
        return tiny.Recognizer(folder, self._language, at_once)


class Following:
    """What is being said in one recording. `text` only grows. Some speech models also have words that may still
    change, in `open`. Those are read along by the model that answers, but apps get them once they are settled."""

    def __init__(
        self,
        recognizer: Future,
        pool: ThreadPoolExecutor,
        rate: int,
        on_words,
        language: str,
        sums_up: bool = False,
    ):
        self._recognizer, self._pool, self._rate, self._on_words = recognizer, pool, rate, on_words
        self._stream, self._language = None, language
        self._sums_up, self._last, self._ended = sums_up, False, False
        self._resampler = None if rate == RATE else Resampler(rate)
        self._waiting = bytearray(int(LEAD * rate) * 2)
        self._working: asyncio.Task | None = None
        self.heard = 0  # bytes so far
        self.text = self.open = ""
        self.over = False  # whether the silence after the last word was made up already
        self._skipped = b""  # the last real sound since then

    def hear(self, pcm: bytes, quiet: float = 0) -> None:
        """`quiet` is for how many seconds nobody has spoken, at the end of this."""
        self.heard += len(pcm)
        if self.over and quiet:
            self._skipped = (self._skipped + pcm)[-int(AGAIN * self._rate) * 2 :]
            return
        if self.over:
            self.over, pcm, self._skipped = False, self._skipped + pcm, b""
        self._waiting += pcm
        if quiet >= MAYBE_OVER:
            self.over = True
            self._pause(quiet)
        self._go_on()

    def _pause(self, quiet: float) -> None:
        self._last = self._sums_up
        if not self._sums_up:
            self._waiting += bytes(max(0, int((TAIL - quiet) * self._rate)) * 2)

    def _go_on(self) -> None:
        ready = self._recognizer.done()  # if not, the sound waits here
        more = self._waiting or self._last or (self._ended and self.open)
        if ready and more and (self._working is None or self._working.done()):
            self._working = asyncio.create_task(self._work())

    async def now(self) -> str:
        """The words of everything heard until now."""
        if not self._recognizer.done():
            raise Unavailable("the speech model is still being downloaded")
        self._go_on()
        if self._working:
            try:
                await asyncio.shield(self._working)
            except (RuntimeError, ValueError) as e:
                raise EngineError(f"speech was not written down: {e}") from e
        return (self.text + self.open).strip()

    def end(self, quiet: float = 0) -> None:
        """Nothing more comes. The last `quiet` seconds were silence already."""
        if not self.over:
            self._pause(quiet)
        self._ended = True
        self._go_on()

    async def _work(self) -> None:
        while self._waiting or self._last:
            pcm, last = bytes(self._waiting), self._last
            self._waiting.clear()
            self._last = False
            text, self.open = await asyncio.get_running_loop().run_in_executor(
                self._pool, self._decode, pcm, last
            )
            more, self.text = text[len(self.text) :], text
            if more and self._on_words:
                await self._on_words(more)
        if self._ended and self.open:
            more, self.text, self.open = self.open, self.text + self.open, ""
            if self._on_words:
                await self._on_words(more)

    def _decode(self, pcm: bytes, last: bool) -> tuple[str, str]:
        import numpy

        recognizer = self._recognizer.result()
        if not self._stream:
            self._stream = recognizer.create_stream()
            self._stream.set_option("language", self._language or "auto")
        samples = numpy.frombuffer(pcm, dtype=numpy.int16).astype(numpy.float32) / 32768
        if self._resampler:
            samples = self._resampler(samples)
        self._stream.accept_waveform(RATE, samples)
        while recognizer.is_ready(self._stream):
            recognizer.decode_stream(self._stream)
        if last:
            self._stream.sum_up()
        return recognizer.get_result(self._stream), getattr(self._stream, "open", "")


class Resampler:
    """Brings sound to another rate, by itself that of the speech models, piece by piece. sherpa-onnx could do that too, but it prints
    four lines for each recording."""

    WIDTH = 16  # zero crossings on each side

    def __init__(self, rate: int, to: int = RATE):
        import numpy

        common = math.gcd(rate, to)
        self._up, self._down = to // common, rate // common
        cutoff = min(1, to / rate) * 0.95  # of what both rates can hold
        self._half = math.ceil(self.WIDTH / cutoff)
        away = numpy.arange(1 - self._half, self._half + 1) - numpy.arange(self._up)[:, None] / self._up
        window = numpy.cos(numpy.pi / 2 * numpy.clip(away / self._half, -1, 1)) ** 2
        self._filters = (cutoff * numpy.sinc(cutoff * away) * window).astype(numpy.float32)
        self._held = numpy.zeros(self._half - 1, dtype=numpy.float32)
        self._next = 0  # where the next sample is, in steps of 1 / up, from the first one that is held

    def __call__(self, samples):
        import numpy

        held = numpy.concatenate([self._held, samples])
        starts = max(0, len(held) - 2 * self._half + 1)  # places where a whole filter fits
        at = numpy.arange(self._next, starts * self._up, self._down)
        whole, part = at // self._up, at % self._up
        windows = held[whole[:, None] + numpy.arange(2 * self._half)]
        self._next += len(at) * self._down
        gone = min(self._next // self._up, len(held))
        self._next -= gone * self._up
        self._held = held[gone:]
        return numpy.einsum("ij,ij->i", windows, self._filters[part], dtype=numpy.float32)


def _load(folder: Path, threads: int):
    try:
        import sherpa_onnx
    except ImportError as e:
        raise ValueError("writing speech down here needs more: pip install sherpa-onnx numpy") from e
    files = {}
    for part in ("encoder", "decoder", "joiner"):
        found = sorted(folder.glob(f"{part}*.onnx"), key=lambda file: "int8" not in file.name)
        if not found:
            raise ValueError(
                f"{folder} has no {part}*.onnx; give the folder of a streaming model for sherpa-onnx"
            )
        files[part] = str(found[0])
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(folder / "tokens.txt"), num_threads=threads, **files
    )
