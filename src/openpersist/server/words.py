"""Writes speech down while it is being spoken, inside this service and without a graphics card.

Any model that `sherpa-onnx` can stream works, such as NVIDIA's FastConformer. In the file that MODELS names:

    [words]
    engine = "sherpa-onnx"
    folder = "/models/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8"

    [gemma-4-12b]
    ears = "words"

The words are there when someone stops speaking, so an answer doesn't wait for them, and no sound is sent anywhere.
"""

import asyncio
import base64
import io
import wave
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import ClassVar

from openpersist.client.tools import SOURCE
from openpersist.server.engine import EngineError, ModelServer, Reply

THREADS = 2  # for one piece of sound; more hardly helps
TAIL = 0.6  # seconds of silence after the last word, so that it comes out too


class Words(ModelServer):
    """Only writes speech down. Clients can't pick it."""

    settings: ClassVar[dict[str, type]] = {"folder": str, "threads": int}
    picked = needs_url = False
    separates_customers = True  # it keeps nothing between two recordings
    calls_tools = keeps_to_patterns = False

    def __init__(
        self, url: str, model: str, *about, folder: str = "", threads: int = THREADS, recognizer=None
    ):
        super().__init__(url, model)
        self._recognizer = recognizer or _load(Path(folder), threads)
        self._pool = ThreadPoolExecutor(1, "words")  # sessions take turns, a fraction of a second each

    def follow(self, rate: int, on_words: Callable[[str], Awaitable[None]] | None = None) -> "Following":
        return Following(self._recognizer, self._pool, rate, on_words)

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


class Following:
    """What is being said in one recording. Words are only added, and never changed later."""

    def __init__(self, recognizer, pool: ThreadPoolExecutor, rate: int, on_words):
        self._recognizer, self._pool, self._rate, self._on_words = recognizer, pool, rate, on_words
        self._stream = recognizer.create_stream()
        self._waiting = bytearray()
        self._working: asyncio.Task | None = None
        self.heard = 0  # bytes so far
        self.text = ""

    def hear(self, pcm: bytes) -> None:
        self.heard += len(pcm)
        self._waiting += pcm
        if self._waiting and (self._working is None or self._working.done()):
            self._working = asyncio.create_task(self._work())

    async def now(self) -> str:
        """The words of everything heard until now."""
        if self._working:
            try:
                await asyncio.shield(self._working)
            except (RuntimeError, ValueError) as e:
                raise EngineError(f"speech was not written down: {e}") from e
        return self.text.strip()

    def end(self, quiet: float = 0) -> None:
        """Nothing more comes. The last `quiet` seconds were silence already."""
        self.hear(bytes(max(0, int((TAIL - quiet) * self._rate)) * 2))

    async def _work(self) -> None:
        while self._waiting:
            pcm = bytes(self._waiting)
            self._waiting.clear()
            text = await asyncio.get_running_loop().run_in_executor(self._pool, self._decode, pcm)
            more, self.text = text[len(self.text) :], text
            if more and self._on_words:
                await self._on_words(more)

    def _decode(self, pcm: bytes) -> str:
        import numpy

        samples = numpy.frombuffer(pcm, dtype=numpy.int16).astype(numpy.float32) / 32768
        self._stream.accept_waveform(self._rate, samples)
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        return self._recognizer.get_result(self._stream)


def _load(folder: Path, threads: int):
    try:
        import sherpa_onnx
    except ImportError as e:
        raise ValueError(
            f'writing speech down here needs more: pip install "openpersist[words] @ {SOURCE}"'
        ) from e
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
