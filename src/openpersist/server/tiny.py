"""TinyASR, Telegram's small speech model, behind the few methods of sherpa-onnx that words.py uses.

It runs as the WebAssembly file that its makers publish for web pages. So the same file works on Windows, Mac and
Linux, and it can't touch anything on the computer. That needs `wasmtime`, and nothing has to be compiled.

It writes at once what it hears, but may change its mind until a sentence is over. `get_result` has only the words that
stay, and `open` of a stream those that may still change.
"""

import gzip
import json
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

RATE = 16_000
PIECE = 1600  # samples that are handed over at once
MESSAGE = 512  # bytes


class Broken(RuntimeError):
    """Something went wrong inside the WebAssembly file."""


class Recognizer:
    """Several rooms, as only one recording at a time can be worked on in each. One is added when all are taken."""

    def __init__(self, folder: Path, language: str = "", rooms: int = 1):
        try:
            import wasmtime
        except ImportError as e:
            raise ValueError('TinyASR needs more: pip install "openpersist[tinyasr]"') from e
        self._wasmtime, self._most, self._lock = wasmtime, max(1, rooms), threading.Lock()
        try:
            [model] = (folder / "models").glob("*.tzf.gz")
            self._files = [
                gzip.decompress(f.read_bytes()) for f in (model, model.with_name("silero_vad.onnx.gz"))
            ]
            code = (folder / "web" / "tinyasr-relaxed.wasm").read_bytes()
        except (OSError, ValueError) as e:
            raise ValueError(
                f"{folder} needs web/tinyasr-relaxed.wasm, models/silero_vad.onnx.gz and one models/*.tzf.gz of TinyASR"
            ) from e
        config = wasmtime.Config()
        config.wasm_relaxed_simd = True
        self._engine = wasmtime.Engine(config)
        self._module = wasmtime.Module(self._engine, code)
        self._rooms = [Room(wasmtime, self._engine, self._module, *self._files)]
        self.languages = self._rooms[0].languages
        self.language = language or self.languages[0]
        if self.language not in self.languages:
            raise ValueError(f"{model.name} knows {', '.join(self.languages)}, and not {self.language}")

    def create_stream(self) -> "Stream":
        with self._lock:
            room = min(self._rooms, key=lambda room: room.taken, default=None)
            if not room or room.taken and len(self._rooms) < self._most:
                room = Room(self._wasmtime, self._engine, self._module, *self._files)
                self._rooms.append(room)
            room.taken += 1
        return Stream(self, room)

    def leave(self, room: "Room") -> None:
        """Nobody new gets this one. After an error, what is in its memory can't be trusted."""
        with self._lock:
            if room in self._rooms:
                self._rooms.remove(room)

    def is_ready(self, stream: "Stream") -> bool:
        return len(stream.waiting) > 0

    def decode_stream(self, stream: "Stream") -> None:
        stream.work()

    def get_result(self, stream: "Stream") -> str:
        return stream.settled


class Room:
    """One copy of the program with its memory, for one thread at a time."""

    def __init__(self, wasmtime, engine, module, model: bytes, silence: bytes):
        self.lock, self.taken = threading.Lock(), 0
        self.gone: deque[int] = deque()  # recordings that nobody needs any more
        self._store = wasmtime.Store(engine)
        linker = wasmtime.Linker(engine)
        clock = wasmtime.FuncType([], [wasmtime.ValType.f64()])
        linker.define_func("env", "now", clock, time.monotonic)
        self._exports = linker.instantiate(self._store, module).exports(self._store)
        self._memory = self._exports["memory"]
        self._message, self._sound = self._put(bytes(MESSAGE)), self._put(bytes(4 * PIECE))
        places = self._put(model), self._put(silence)
        self._models = self.call(
            "load", places[0], len(model), places[1], len(silence), self._message, MESSAGE
        )
        for place, data in zip(places, (model, silence), strict=True):
            self.call("dealloc", place, len(data))
        if not self._models:
            raise ValueError(f"TinyASR could not be loaded: {self._text(self._message)}")
        count = self.call("lang_count", self._models)
        self.languages = [self._text(self.call("lang", self._models, i)) for i in range(count)]

    def call(self, name: str, *about):
        return self._exports[f"tinyasr_{name}"](self._store, *about)

    def _put(self, data: bytes) -> int:
        place = self.call("alloc", len(data))
        self._memory.write(self._store, data, place)
        return place

    def _text(self, place: int) -> str:
        found, size = bytearray(), self._memory.data_len(self._store)
        while place < size:
            some = self._memory.read(self._store, place, min(size, place + 4096))
            end = some.find(0)
            if end >= 0:
                return (found + some[:end]).decode()
            found, place = found + some, place + len(some)
        raise Broken("TinyASR gave a text without an end")

    @contextmanager
    def _name(self, language: str) -> Iterator[int]:
        name = language.encode() + b"\0"
        place = self._put(name)
        yield place
        self.call("dealloc", place, len(name))

    def begin(self, language: str) -> int:
        while self.gone:
            self.call("session_free", self.gone.popleft())
        # No clock, its usual care with each sentence, and half the work while a sentence goes on.
        with self._name(language) as place:
            session = self.call("session_new", self._models, place, 0, 0, 1, self._message, MESSAGE)
        if not session:
            raise Broken(self._text(self._message))
        return session

    def push(self, session: int, samples) -> list[dict]:
        self._memory.write(self._store, samples.tobytes(), self._sound)
        return self._events(self.call("session_push", session, self._sound, len(samples)))

    def whole(self, language: str, samples) -> list[dict]:
        """The words of a whole sentence, which are better than those from while it was spoken."""
        with self._name(language) as place:
            file = self.call("file_new", self._models, place, 0, self._message, MESSAGE)
        if not file:
            raise Broken(self._text(self._message))
        for i in range(0, len(samples), PIECE):
            piece = samples[i : i + PIECE]
            self._memory.write(self._store, piece.tobytes(), self._sound)
            self.call("file_push", file, self._sound, len(piece))
        self.call("file_finish", file)
        words = []
        while place := self.call("file_next", file):
            words += self._events(place)
        self.call("file_free", file)
        return words

    def _events(self, place: int) -> list[dict]:
        return json.loads(self._text(place)) if place else []


class Stream:
    """One recording."""

    def __init__(self, recognizer: Recognizer, room: Room):
        import numpy

        self._recognizer, self._room, self._session = recognizer, room, 0
        self._language = recognizer.language
        self.waiting = self._unsettled = numpy.zeros(0, numpy.float32)
        self._begins = 0  # which sample the first one of those is
        self.settled = self.open = ""

    def set_option(self, name: str, value: str) -> None:
        """A language it doesn't know changes nothing, as with the other speech models."""
        plain = value.lower().split("-")[0]
        if name == "language" and plain in self._recognizer.languages:
            self._language = plain

    def accept_waveform(self, rate: int, samples) -> None:
        import numpy

        self.waiting = numpy.concatenate([self.waiting, samples]).astype(numpy.float32)

    def work(self) -> None:
        import numpy

        piece, self.waiting = self.waiting[:PIECE], self.waiting[PIECE:]
        self._unsettled = numpy.concatenate([self._unsettled, piece])
        for event in self._ask(lambda room: room.push(self._session, piece)):
            if event["type"] == "commit" and event["words"]:
                self.settled, self.open = _joined(event["words"], self.settled), ""
                over = max(0, int(event["words"][-1]["end"] * RATE) - self._begins)
                self._unsettled = self._unsettled[over:]
                self._begins += over
            elif event["type"] == "partial":
                self._leave_open(event["open"] + event["tail"])

    def sum_up(self) -> None:
        """Reads the last sentence as a whole, in a pause. The speaker may still go on with it."""
        if words := self._ask(lambda room: room.whole(self._language, self._unsettled)):
            self._leave_open(words)

    def _leave_open(self, words: list[dict]) -> None:
        # Three dots only say that more may come.
        self.open = _joined(words, self.settled)[len(self.settled) :].removesuffix("...")

    def _ask(self, step: Callable[[Room], list[dict]]) -> list[dict]:
        room = self._room
        with room.lock:
            try:
                self._session = self._session or room.begin(self._language)
                return step(room)
            except (self._recognizer._wasmtime.Trap, self._recognizer._wasmtime.WasmtimeError) as e:
                self._recognizer.leave(room)
                raise Broken(f"TinyASR stopped: {e}") from e

    def __del__(self):
        # Only noted here: this may run at any time, even while the room is busy on this very thread.
        if self._session:
            self._room.gone.append(self._session)
        self._room.taken -= 1


def _joined(words: list[dict], before: str = "") -> str:
    for word in words:
        before += ("" if word.get("join") or not before else " ") + word["text"]
    return before
