"""`openpersist up`: the service and a model on this computer, with nothing else to install or start.

A model that Ollama, LM Studio, vLLM or llama.cpp already offers here is used where it is; platforms.py finds it.
Otherwise the model runs in a llama.cpp of our own, which has ready-made programs for Windows, macOS and Linux. The
first start downloads that and the model. Sessions are saved in one file.
"""

import argparse
import asyncio
import ctypes
import hashlib
import importlib.util
import logging
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from dataclasses import dataclass
from functools import partial
from math import inf
from pathlib import Path

import httpx

from openpersist.listed import LISTED
from openpersist.server import platforms
from openpersist.server.app import Service
from openpersist.server.door import door
from openpersist.server.engine import CONTEXT, ENOUGH, LlamaCpp, ModelServer, Starting, http_to
from openpersist.server.platforms import Found, Problem
from openpersist.server.store import FileStore
from openpersist.server.words import Words

log = logging.getLogger(__name__)

BUILD = "b13636"  # of llama.cpp; the one that our tests with real models used
RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}"
# Its files, with their size and SHA-256. They are here because GitHub only answers 60 questions about releases an hour
# for a whole office or VPN. The workflow "up" prints them for another BUILD.
PROGRAMS = {
    f"llama-{BUILD}-bin-macos-arm64.tar.gz": (
        17_904_741,
        "a594ef242938f86ce41a4bab8c958d1a3256e3db94d207e63050c40370c064b4",
    ),
    f"llama-{BUILD}-bin-ubuntu-vulkan-x64.tar.gz": (
        29_495_405,
        "3bf050c0099229be0faef2627cf56e345a7c101e05122d2d0cc6abb7c1c19b7c",
    ),
    f"llama-{BUILD}-bin-ubuntu-vulkan-arm64.tar.gz": (
        24_923_981,
        "600d60ae26529885c207fda6146c8db98d0602ef1191fbedf8343d926e3bcd52",
    ),
    f"llama-{BUILD}-bin-win-vulkan-x64.zip": (
        31_155_240,
        "53b2798a10f5a336992037d8801986596dfb0050c068c7cfff16e9ee789596eb",
    ),
    f"llama-{BUILD}-bin-win-cpu-arm64.zip": (
        15_588_206,
        "a9e37fcdfeb81cc3ec3ef8737c7503f2e3716f079943f0acefbaad35c88ce798",
    ),
    f"llama-{BUILD}-bin-win-cuda-12.4-x64.zip": (
        409_745_269,
        "4fe46c186de34e3cbaa6388fa358d7e5dfb065726079c7313e07e6f11b176509",
    ),
    f"llama-{BUILD}-bin-win-cuda-13.5-x64.zip": (
        241_016_395,
        "53e9978f461657c3b3623b2e5e9886f7825e7ee841f779ee500d4cc8003f6a4b",
    ),
    f"llama-{BUILD}-bin-win-cuda-13.5-arm64.zip": (
        228_073_308,
        "775bb57827f21e93ac7586c36db13c7b298924ad7e356523f9b38597661f6872",
    ),
    "cudart-llama-bin-win-cuda-12.4-x64.zip": (
        391_443_627,
        "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
    ),
    "cudart-llama-bin-win-cuda-13.5-x64.zip": (
        426_314_199,
        "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    ),
    "cudart-llama-bin-win-cuda-13.5-arm64.zip": (
        278_821_062,
        "f89e7b2457f627d052dd99f42205ddfd01964454809754cdc649cffc74320dca",
    ),
}
ROOM = 3  # GB beside the model's own that the fast way takes, with some to spare
BESIDE = 1.5  # GB beside the model's own that it needs at least
# At once. The model answers them in turn; more than one is for programs that were just restarted.
SESSIONS = 4
WAKES_IN, PAUSE = 300, 3  # seconds that a sleeping model server has to start, and between asking it
SPARE = 1  # GB that stay free on the disk after a model was downloaded; the speech model needs some of it
SILENCE = 120  # seconds until the model is asked again; without a good card, one picture can take a minute


@dataclass(frozen=True)
class Model:
    weights: str | Path  # on Hugging Face, as llama.cpp takes it, or a file that is already here
    download: int  # GB, roughly
    hears: bool | None  # None: llama.cpp says so once it runs
    memory: int | None = None  # GB that belong on the graphics card, if it isn't all of the download
    flags: tuple[str, ...] = ()  # what llama.cpp needs for this model alone
    thoughts: int = 0  # tokens that it may think before each answer
    helper: float = 0  # GB of the small model that guesses its next words

    @property
    def size(self) -> float:
        """The GB of it that the graphics card should hold."""
        if isinstance(self.weights, Path):
            return self.weights.stat().st_size / 1e9
        return self.memory or self.download


MODELS = {
    name: Model(
        about["weights"],
        about["download"],
        about["hears"],
        about.get("memory"),
        tuple(about.get("flags", ())),
        about.get("thoughts", 0),
        about.get("helper", 0),
    )
    for name, about in LISTED.items()
}


@dataclass(frozen=True)
class SpeechModel:
    folder: str  # as sherpa-onnx publishes it
    size: int  # bytes of the download
    sha256: str


# What writes speech down, so that every model gets it as text. NVIDIA made both.
EARS = {
    "nemotron-3.5": SpeechModel(  # finds out by itself which of 28 languages is spoken
        "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11",
        475_271_763,
        "c6bf5e0df765f9d5b43bc9e0536d4b4b3e7d40bdf5ecf13e45f134c51c05ae3a",
    ),
    "fastconformer": SpeechModel(  # English only, and lighter
        "sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8",
        102_813_625,
        "7bd33a914e93370a1ba9c2066d9e841bdcad8613fa2a00537c1ae15d851a14d8",
    ),
}
SPEECH_MODELS = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"


def find(name: str) -> tuple[str, Model] | None:
    """One of ours by its name, or a .gguf file by its path. Gives what programs call it, and the model."""
    if name in MODELS:
        return name, MODELS[name]
    file = Path(name).expanduser()
    if file.suffix == ".gguf" and file.is_file():
        # Not where a link leads: Hugging Face keeps links side by side, and the files elsewhere under other names.
        return file.stem, Model(file.absolute(), 0, hears=None)
    return None


BIG, MIDDLE = 15, 7.5  # GB; NVIDIA cards sold with 16 and 8 say a little less


@dataclass(frozen=True)
class Computer:
    system: str  # Windows, Darwin or Linux
    arm: bool
    gpu: str = ""  # the name of an NVIDIA card, or Apple's chip
    memory: float = 0  # GB that the GPU can use; 0 if we can't tell
    cuda: tuple[int, ...] = ()  # the newest version that the driver takes
    free: float = 0  # GB of the memory that nothing else uses now

    def model(self) -> str:
        """The best model that leaves room for what else is open."""
        # A Mac's memory is for everything that runs, and not only for the model.
        big, middle = (24, 16) if self.system == "Darwin" else (BIG, MIDDLE)
        if self.memory >= big:
            return "gemma-4-12b"
        return "gemma-4-e4b" if self.memory >= middle else "gemma-4-e2b"

    def fits(self, size: float) -> bool:
        """Whether a model of this many GB can answer soon. An unknown card is taken for a small one."""
        memory = (
            self.memory / 2 if self.system == "Darwin" else self.memory
        )  # a Mac shares it with everything
        return size + BESIDE <= (memory or 8)

    def files(self) -> list[str]:
        """The files of llama.cpp that this computer needs, the program itself first."""
        arch = "arm64" if self.arm else "x64"
        if self.system == "Darwin":
            if not self.arm:
                raise Problem("Macs with an Intel chip are too slow for this.")
            return [f"llama-{BUILD}-bin-macos-arm64.tar.gz"]
        if self.system == "Windows":
            if self.cuda >= (12, 4):
                name = f"bin-win-cuda-{'13.5' if self.cuda >= (13, 5) or self.arm else '12.4'}-{arch}.zip"
                return [f"llama-{BUILD}-{name}", f"cudart-llama-{name}"]
            if self.arm:
                return [f"llama-{BUILD}-bin-win-cpu-arm64.zip"]
            return [f"llama-{BUILD}-bin-win-vulkan-x64.zip"]  # cards from AMD and Intel, or none
        return [f"llama-{BUILD}-bin-ubuntu-vulkan-{arch}.tar.gz"]


def this_computer() -> Computer:
    system, arm = platform.system(), platform.machine().lower() in ("arm64", "aarch64")
    if system == "Darwin":
        memory = int(_output("sysctl", "-n", "hw.memsize") or 0) / 2**30
        return Computer(
            system, arm, _output("sysctl", "-n", "machdep.cpu.brand_string"), memory, free=memory / 2
        )
    cards = _output(
        "nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"
    )
    if not cards:
        return Computer(system, arm)
    # With several cards, llama.cpp shares the model between them. The first one is enough to choose by.
    name, memory, free = cards.splitlines()[0].rsplit(",", 2)
    said = re.search(r"CUDA[\w ]*Version\s*:\s*(\d+)\.(\d+)", _output("nvidia-smi"))
    cuda = (int(said[1]), int(said[2])) if said else ()
    return Computer(system, arm, name.strip(), float(memory) / 1024, cuda, float(free) / 1024)


def _output(*command: str) -> str:
    try:
        done = subprocess.run(
            command, check=False, capture_output=True, text=True, errors="replace", timeout=20
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def folder() -> Path:
    """Where downloads and saved sessions go, unless told otherwise."""
    home = Path.home()
    match platform.system():
        case "Windows":
            return Path(os.environ.get("LOCALAPPDATA") or home / "AppData/Local") / "openpersist"
        case "Darwin":
            return home / "Library/Application Support/openpersist"
    return Path(os.environ.get("XDG_DATA_HOME") or home / ".local/share") / "openpersist"


# llama.cpp


def llama_server(computer: Computer, home: Path) -> Path:
    """The program that runs the model: ours if it was downloaded before, or else a new download."""
    wanted = computer.files()
    kind = re.sub(r"\W+", "-", re.sub(r"\.\d+", "", wanted[0].partition("-bin-")[2]))
    place = home / "llama.cpp" / f"{BUILD}-{kind}"
    if not place.exists():
        place.parent.mkdir(parents=True, exist_ok=True)
        with (
            tempfile.TemporaryDirectory(dir=place.parent) as unfinished,
            httpx.Client(follow_redirects=True, timeout=60) as http,
        ):
            unpacked = Path(unfinished) / "unpacked"
            unpacked.mkdir()
            for name in wanted:
                _unpack(_download(http, f"{RELEASE}/{name}", *PROGRAMS[name], Path(unfinished)), unpacked)
            unpacked.rename(place)  # only now, so that a download that broke off is not taken for a whole one
    name = "llama-server.exe" if computer.system == "Windows" else "llama-server"
    program = next(place.rglob(name), None)
    if program is None:
        raise Problem(f"{place} has no {name}. Delete that folder and try again.")
    return program


def speech_model(model: SpeechModel, home: Path) -> Path:
    """The folder of a model that writes speech down, downloaded if it isn't here yet."""
    place = home / "speech" / model.folder
    if not place.exists():
        place.parent.mkdir(parents=True, exist_ok=True)
        url = f"{SPEECH_MODELS}/{model.folder}.tar.bz2"
        with (
            tempfile.TemporaryDirectory(dir=place.parent) as unfinished,
            httpx.Client(follow_redirects=True, timeout=60) as http,
        ):
            _unpack(_download(http, url, model.size, model.sha256, Path(unfinished)), Path(unfinished))
            (Path(unfinished) / model.folder).rename(place)
    return place


def _download(http: httpx.Client, url: str, size: int, sha256: str, to: Path) -> Path:
    file, checksum = to / url.rpartition("/")[2], hashlib.sha256()
    print(f"Downloading {file.name} ({size / 1e6:.0f} MB)", flush=True)
    with http.stream("GET", url) as answer, file.open("wb") as out:
        answer.raise_for_status()
        for chunk in answer.iter_bytes(1 << 20):
            checksum.update(chunk)
            out.write(chunk)
    if checksum.hexdigest() != sha256:
        raise Problem(f"{file.name} did not arrive as it was published. Try again.")
    return file


def _unpack(archive: Path, to: Path) -> None:
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(to)
    else:
        with tarfile.open(archive) as t:
            t.extractall(to, filter="data")


# Gemma 4 looks back over a short window in most of its layers, and llama.cpp keeps no more than that. So it reads
# about 1,000 tokens again for every answer, unless it is told to keep everything. On an RTX 4080 a call then began
# after 0.12 s instead of 0.3 s, for 2 GB more. Half the precision for what is kept saves another 2 GB.
FAST = ["--swa-full", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]


# Gemma 4 comes with a small model that guesses the next few words, and the big one only checks them, all at once. On an RTX 4080 a click took 0.22 s instead of 0.36. llama.cpp finds the file beside the model's.
HELPED = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"]


def helps(computer: Computer, model: Model) -> bool:
    """Whether to load the small model too. We only measured it on NVIDIA cards, and it needs room beside the rest."""
    card = computer.system != "Darwin" and bool(computer.gpu)
    return card and bool(model.helper) and computer.free >= _fast_from(model) + model.helper


def _fast_from(model: Model) -> float:
    """The GB that have to be free for it."""
    return model.size + ROOM


def reads_ahead(computer: Computer, model: Model) -> bool:
    """Whether reading each picture as it arrives is worth it, if nobody said. It keeps an RTX 4080 busy for a fifth of
    the time, but a laptop for most of it."""
    big = computer.system != "Darwin" and bool(computer.gpu) and computer.memory >= BIG
    return big and computer.free >= _fast_from(model)


def command(program: Path | str, model: Model, port: int, free: float, helped: bool = False) -> list[str]:
    if isinstance(model.weights, Path):
        eyes = next(iter(sorted(model.weights.parent.glob("*mmproj*.gguf"))), None)
        if eyes is None:
            raise Problem(f"To see, {model.weights.name} needs its mmproj file in the same folder.")
        files = ["-m", str(model.weights), "--mmproj", str(eyes)]
    else:
        files = ["-hf", model.weights]
    return [
        *(str(program), *files, "--host", "127.0.0.1", "--port", str(port), "--jinja"),
        *model.flags,
        # The second place is for writing down speech. In the only one, that would make the model forget the session.
        *("--ctx-size", str(CONTEXT), "--parallel", "2", "--kv-unified"),
        *(FAST if free >= _fast_from(model) else []),
        *(HELPED if helped else []),
        *("--cache-ram", "0"),  # it would keep old prompts in the computer's own memory, up to 8 GB
        "--no-ui",
    ]


class ModelProcess:
    """llama.cpp, started again if it stops."""

    def __init__(self, command: list[str], url: str, home: Path):
        self.command, self.url = command, url
        self.log, self.weights = home / "model.log", _weights(home)
        self._process: subprocess.Popen | None = None

    def _start(self) -> None:
        with self.log.open("wb") as out:
            self._process = subprocess.Popen(
                self.command,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                env=os.environ | {"LLAMA_CACHE": str(self.weights)},
            )

    async def ready(self) -> None:
        """Starts it, and waits until the model is loaded. Says how the download goes."""
        self.weights.mkdir(parents=True, exist_ok=True)
        before, shown, waited = _size(self.weights), 0.0, 0
        self._start()
        async with http_to(self.url) as http:
            while True:
                with suppress(httpx.HTTPError):
                    if (await http.get("/health", timeout=5)).status_code == 200:
                        return
                if self._process.poll() is not None:
                    if (
                        HELPED[0] in self.command
                    ):  # its file can't be downloaded now, or the card is fuller than it said
                        print("Starting again without the small model that makes answers faster.", flush=True)
                        at = self.command.index(HELPED[0])
                        self.command = self.command[:at] + self.command[at + len(HELPED) :]
                        self._start()
                        continue
                    raise Problem(f"The model could not be started:\n{self.last_words()}")
                await asyncio.sleep(1)
                waited += 1
                if waited % 10 == 0 and (now := _size(self.weights) - before) > shown:
                    shown = now
                    print(f"  {shown / 1e9:.1f} GB downloaded", flush=True)

    async def keep_running(self) -> None:
        while True:
            await asyncio.sleep(1)
            if self._process.poll() is not None:
                print(f"The model stopped, so it is started again. {self.log} says why.", flush=True)
                self.log.replace(self.log.with_name("model-stopped.log"))
                self._start()
                await asyncio.sleep(5)  # so that one that can't run is not started all the time

    def stop(self) -> None:
        if self._process and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(10)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()

    async def answers(self) -> bool:
        async with http_to(self.url) as http:
            with suppress(httpx.HTTPError):
                return (await http.get("/health", timeout=5)).is_success
        return False

    def last_words(self) -> str:
        last = self.log.read_text(encoding="utf-8", errors="replace").splitlines()[-8:]
        return "\n".join([*last, f"More in {self.log}"])


def _weights(home: Path) -> Path:
    return Path(os.environ.get("LLAMA_CACHE") or home / "models")


def _is_here(model: Model, place: Path) -> bool:
    """Whether llama.cpp has downloaded it before. It keeps each model as Hugging Face's own tools do."""
    repository, kind = model.weights.split(":")
    snapshots = place / f"models--{repository.replace('/', '--')}" / "snapshots"
    parts = list(snapshots.glob(f"*/**/*{kind}-*-of-*.gguf"))  # a big one comes in several files
    whole = parts and len({file.name for file in parts}) == int(parts[0].stem.rpartition("-")[2])
    return bool(whole) or any(snapshots.glob(f"*/**/*{kind}.gguf"))


def _helper_is_here(model: Model, place: Path) -> bool:
    repository = model.weights.split(":")[0]
    return any(place.glob(f"models--{repository.replace('/', '--')}/snapshots/*/mtp-*.gguf"))


def _size(place: Path) -> int:
    total = 0
    for file in place.rglob("*"):
        with suppress(OSError):  # a file that was just renamed
            total += 0 if file.is_symlink() or file.is_dir() else file.stat().st_size
    return total


def _see_that_it_fits(model: Model, place: Path) -> None:
    """Says that the disk is too full before a download of several GB, and not at the end of it."""
    begun = _size(place / f"models--{model.weights.split(':')[0].replace('/', '--')}") / 1e9
    disk = next(folder for folder in (place, *place.parents) if folder.exists())
    needed, free = max(0, model.download - begun) + SPARE, shutil.disk_usage(disk).free / 1e9
    if free >= needed:
        return
    full = f"this model needs {needed:.0f} GB, and {free:.1f} GB is free at {disk}."
    if sys.platform == "darwin":  # it makes room by itself, but doesn't say how much
        print(f"The disk may be too full: {full}", flush=True)
        return
    raise Problem(
        f"The disk is too full: {full} Make room, take a smaller one from `openpersist models`, or name a folder on"
        " another disk with --folder."
    )


def _go_before_others() -> None:
    """On a busy Windows computer, finding speech would fall far behind the sound: Silero uses four threads there that
    wait for each other, and has no setting for that. This service needs little time, but at once. The model server
    that it starts keeps the usual priority."""
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x8000)  # above normal; if it fails, all goes on


def _in_use(port: int) -> bool:
    with socket.socket() as s:
        if os.name == "posix":  # there, a port that was closed a moment ago counts as in use without this
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return True
    return False


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# The command


@asynccontextmanager
async def serving(
    engine: ModelServer,
    port: int,
    home: Path,
    origins: list[str],
    ears: Callable[[], Words | None] | None = None,
):
    """The service on this computer, with one model.

    `ears` gives what writes speech down, so that the model reads what is said instead of hearing it. It is called at
    once, because it may have to be downloaded, beside the model. Wait for the task that this gives.
    """
    home.mkdir(parents=True, exist_ok=True)
    engine.silence, store = SILENCE, FileStore(home / "sessions.db")

    async def listen() -> None:
        if ears and (found := await asyncio.to_thread(ears)):
            engine.ears, engine.hears = found, False

    await store.open()
    listening = asyncio.create_task(listen())
    try:
        entry = door(os.environ.get("SERVER_KEY", ""))
        async with Service([engine], store, entry, SESSIONS, origins=origins).serve("127.0.0.1", port):
            yield listening
    finally:
        listening.cancel()
        await asyncio.gather(listening, return_exceptions=True)
        await engine.close()
        if engine.ears:
            await engine.ears.close()
        await store.close()


@asynccontextmanager
async def running(
    name: str,
    port: int,
    home: Path,
    program: Path | str,
    origins: list[str],
    free: float = 0,
    ears: Callable[[], Words | None] | None = None,
    ahead: bool = False,
    reflexes: bool = False,
    helped: bool = False,
):
    """The service with a model in our own llama.cpp, ready to take sessions. With `ahead`, the model reads new pictures
    before anyone asks for an answer, which only always helps if llama.cpp keeps everything that it has read."""
    home.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{_free_port()}"
    name, model = find(name)
    port_of_model = int(url.rsplit(":", 1)[1])
    process = ModelProcess(command(program, model, port_of_model, inf if ahead else free, helped), url, home)
    engine = LlamaCpp(url, name)
    engine.hears, engine.context, engine.ahead = bool(model.hears), CONTEXT, ahead
    engine.thoughts, engine.reflexes = model.thoughts, reflexes
    try:
        # The port first: if another one is running already, this says so before a long download.
        async with serving(engine, port, home, origins, ears) as listening:
            await process.ready()
            await listening
            if model.hears is None:  # someone's own file, which may be any model
                [about] = await platforms.at(url)
                engine.hears = bool(about.hears and not engine.ears)
                try:
                    await _try(engine, about)
                except Problem as e:
                    if not await process.answers():  # its own last words say more than that
                        raise Problem(f"The model stopped while it was tried:\n{process.last_words()}") from e
                    raise
            again = asyncio.create_task(process.keep_running())
            try:
                yield listening
            finally:
                again.cancel()
    finally:
        process.stop()


async def _try(engine: ModelServer, model: Found) -> None:
    if model.lacks:
        raise Problem(f"{engine.model} {model.lacks}. `openpersist models` lists what works here.")
    print(f"Trying {engine.model}: it gets two pictures and has to call a function.", flush=True)
    try:
        await _once_awake(lambda: platforms.try_out(engine, model.hears))
    except (Problem, Starting) as e:
        raise Problem(f"{engine.model} can't be used. {e} `openpersist models` lists others.") from e
    if engine.always_thinks:
        print(f"{engine.model} always thinks first, so it answers later than others.", flush=True)


async def _once_awake(ask: Callable[[], Awaitable]):
    """Asks a model server until it is there. A rented GPU that sleeps when nobody uses it needs minutes to start."""
    until, told = time.monotonic() + WAKES_IN, False
    while True:
        try:
            return await ask()
        except (httpx.TimeoutException, httpx.HTTPStatusError, Starting):
            if time.monotonic() > until:
                raise
            if not told:
                print("The model server is still starting. That can take a few minutes.", flush=True)
            told = True
            await asyncio.sleep(PAUSE)


# Models that are here already


def best(found: list[Found], computer: Computer) -> list[Found]:
    """Those that can be taken without asking: the ones that hear first, and of these the largest that fits."""
    fitting = [model for model in found if model.known and not model.lacks and computer.fits(model.size)]
    return sorted(fitting, key=lambda model: (not model.hears, -model.size))


async def borrow(name: str, at: str, computer: Computer) -> ModelServer | None:
    """Connects to a model that another program here offers, or a server elsewhere, and sees that it works.

    None if nothing suitable is there, and one of our own can be started instead.
    """
    key = os.environ.get("ENGINE_KEY", "") if at else ""  # it is for that server, and no other
    if at:
        if "://" not in at:
            raise Problem(f"Write the address with https:// in front: https://{at}")
        try:
            found = await _once_awake(lambda: platforms.at(at, key))
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as e:
            raise Problem(f"No model server could be reached at {at}: {e or type(e).__name__}") from e
    else:
        found, _ = await platforms.here()
    if name:
        candidates = [model for model in found if name in (model.name, model.name.removesuffix(":latest"))]
    elif at:
        usable = [model for model in found if not model.lacks] or found
        candidates = usable if len(usable) == 1 else []
    else:
        candidates = best(found, computer)
    must = at or (name and not find(name))
    if not candidates and must:
        names = [model.name for model in found if not model.lacks] + [*MODELS] * (not at)
        some = ", ".join(names[:20]) + ", ..." * (len(names) > 20)
        wrong = f"There is no model {name}" if name else "Say which model with --model"
        raise Problem(f"{wrong}. {at or 'This computer'} has {some or 'none that can be used'}.")
    for model in candidates:
        engine = platforms.connect(model, key)
        try:
            if not model.lacks:
                print(f"Found {model.name} in {model.platform}{f' at {at}' if at else ''}.", flush=True)
            await _try(engine, model)
            return engine
        except Problem as e:
            await engine.close()
            if must:
                raise
            print(e, flush=True)
    return None


def _ears(name: str, home: Path) -> Words | None:
    if name == "none":
        return None
    if not importlib.util.find_spec("sherpa_onnx"):
        print("Nothing can write speech down on this computer, so the model has to hear by itself.")
        return None
    try:
        return Words("", name, folder=str(speech_model(EARS[name], home)))
    except (Problem, httpx.HTTPError, OSError, ValueError, RuntimeError) as e:
        # Typed programs work without it, and it is tried again at the next start.
        print(f"The speech model could not be had, so the model has to hear by itself: {e}", flush=True)
        return None


def _speech_download(name: str, home: Path) -> list[tuple[float, str]]:
    """The GB and what they are for, if it isn't here yet."""
    if name == "none" or (home / "speech" / EARS[name].folder).exists():
        return []
    return [(EARS[name].size / 1e9, "what writes speech down")]


def _said(downloads: list[tuple[float, str]]) -> str:
    if not downloads:
        return ""
    return f" This downloads about {sum(d[0] for d in downloads):.1f} GB, once: {' and '.join(d[1] for d in downloads)}."


async def up(a: argparse.Namespace) -> None:
    if _in_use(a.port):  # said before anything is downloaded
        raise Problem(
            f"Port {a.port} is in use, perhaps by another `openpersist up`. Stop that one, or add --port {a.port + 1}."
        )
    _go_before_others()
    computer = this_computer()
    chosen = a.model or computer.model()
    ours = None if a.at else find(chosen)
    ears = partial(_ears, a.ears, a.folder)
    # Our own model is taken if it was downloaded before, and then what else is here, also under the same name.
    if ours is None or (ours[1].download and not _is_here(ours[1], _weights(a.folder))):
        engine = await borrow(a.model or "", a.at, computer)
        if engine:
            if engine.context and engine.context < ENOUGH:
                print(
                    f"It was started with room for {engine.context:,} tokens, so it forgets sooner in a long session."
                    f" {ENOUGH:,} are better.",
                    flush=True,
                )
            if not engine.hears and a.ears == "none":
                print("It takes no sound. Leave out --ears to have speech written down for it.", flush=True)
            engine.ahead, engine.reflexes = bool(a.ahead) and engine.keeps_prompts, a.reflexes
            if a.ahead and not engine.ahead:
                print("--ahead does nothing here: it needs llama.cpp or vLLM.", flush=True)
            if downloads := _speech_download(a.ears, a.folder):
                print(_said(downloads).strip(), flush=True)
            return await _serve(serving(engine, a.port, a.folder, a.origin, ears), a.port, engine.model)
    name, model = ours
    if computer.gpu:
        print(f"{computer.gpu}, {computer.memory:.0f} GB")
    else:
        print("No NVIDIA card found. Another card is used if it can be; without one, answers take very long.")
    new = model.download and not _is_here(model, _weights(a.folder))
    if new:
        _see_that_it_fits(model, _weights(a.folder))
    program = a.llama_server or await asyncio.to_thread(llama_server, computer, a.folder)
    helped = helps(computer, model)
    downloads = [(model.download, "the model itself")] * bool(new)
    if helped and not _helper_is_here(model, _weights(a.folder)):
        downloads.append((model.helper, "a small one that makes its answers faster"))
    downloads += _speech_download(a.ears, a.folder)
    print(f"Starting {name}.{_said(downloads)}", flush=True)
    needed = _fast_from(model)
    if computer.system != "Darwin" and computer.free < needed <= computer.memory:  # on a Mac we only guess
        print(
            f"Answers will start later than they could: {computer.free:.0f} GB of the graphics memory is free, and"
            f" {needed:.0f} would be better. Close other programs and start again to change that.",
            flush=True,
        )
    ahead = reads_ahead(computer, model) if a.ahead is None else a.ahead
    session = running(
        chosen, a.port, a.folder, program, a.origin, computer.free, ears, ahead, a.reflexes, helped
    )
    await _serve(session, a.port, name)


async def _serve(service: AbstractAsyncContextManager, port: int, name: str) -> None:
    async with service as listening:
        await listening
        print(f"\nReady at ws://127.0.0.1:{port} with the model {name}. Ctrl+C stops it.", flush=True)
        if os.environ.get("SERVER_KEY"):
            print("Programs need the same key, in OPENPERSIST_KEY.", flush=True)
        await asyncio.Event().wait()


async def list_models(home: Path) -> None:
    """Prints which models can be used on this computer, which can't and why, and what to type."""
    computer = this_computer()
    found, notes = await platforms.here()
    if computer.gpu:
        print(f"This computer: {computer.gpu}, {computer.memory:.0f} GB\n")
    rows, others = [], best(found, computer)
    for model in others + [m for m in found if not m.lacks and not m.known]:
        senses = "sees, hears, calls functions" if model.hears else "sees, calls functions"
        rows.append((model.name, model.platform, senses if model.known else "tried when you start it"))
    for name, model in MODELS.items():
        here = _is_here(model, _weights(home))
        if not here and any(name == m.name and not m.lacks for m in found):
            continue  # that one is taken
        if computer.fits(model.size) or name == computer.model():
            senses = "sees, hears, calls functions" if model.hears else "sees, calls functions"
            # Nobody has to download another one if there is one that works.
            best_one = ", suits this computer best" * (name == computer.model() and (here or not others))
            rows.append(
                (name, "downloaded" if here else f"{model.download} GB to download", senses + best_one)
            )
    print("You can use:")
    _print_table(rows)
    if unfit := [(m.name, m.platform, m.lacks) for m in found if m.lacks]:
        print("\nYou can't use:")
        _print_table(unfit)
    if large := [m for m in found if not m.lacks and m.known and not computer.fits(m.size)]:
        print("\nToo large to answer soon on this computer, as far as we can tell:")
        _print_table([(m.name, m.platform, f"{m.size:.0f} GB") for m in large])
    for note in notes:
        print(f"\n{note}")
    print(
        "\nStart one with `openpersist up --model NAME`. Without --model, the best one that is here is taken."
    )


def _print_table(rows: list[tuple[str, ...]]) -> None:
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    for row in rows:
        print("  " + "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip())


def models(arguments: list[str]) -> None:
    p = argparse.ArgumentParser(
        prog="openpersist models",
        description="List the models that can be used on this computer: those that Ollama, LM Studio, vLLM or "
        "llama.cpp has here, and those that openpersist can download.",
    )
    p.add_argument("--folder", type=Path, default=folder(), help="where `openpersist up` keeps its downloads")
    asyncio.run(list_models(p.parse_args(arguments).folder))


async def _until_stopped(work: Coroutine) -> None:
    """A closed terminal window and a plain `kill` stop it as Ctrl+C does. Otherwise the model would stay in memory."""
    for name in ("SIGTERM", "SIGHUP"):
        kind = getattr(signal, name, None)  # Windows has no SIGHUP
        if (
            kind and signal.getsignal(kind) is not signal.SIG_IGN
        ):  # as `nohup` has it, to go on without a window
            with suppress(NotImplementedError):  # Windows
                asyncio.get_running_loop().add_signal_handler(kind, asyncio.current_task().cancel)
    await work


def main(arguments: list[str]) -> None:
    p = argparse.ArgumentParser(
        prog="openpersist up", description="Run openpersist and a model on this computer."
    )
    p.add_argument(
        "--model",
        metavar="MODEL",
        help="instead of the best one that is here: a name from `openpersist models`, or a .gguf file that you have",
    )
    p.add_argument(
        "--at",
        default="",
        metavar="URL",
        help="use a model that runs elsewhere, such as https://gpu.example.com; ENGINE_KEY is its key, if it has one",
    )
    p.add_argument(
        "--ears",
        choices=[*EARS, "none"],
        default=next(iter(EARS)),
        help="what writes down speech for the model: nemotron-3.5 knows 28 languages, fastconformer is lighter and"
        " knows English only. With none, the model hears by itself, if it can",
    )
    p.add_argument(
        "--ahead",
        action=argparse.BooleanOptionalAction,
        help="let the model read each new picture at once, so that answers start sooner. Keeps the graphics card"
        " busier. On if you leave it out and an NVIDIA card with 16 GB or more has room for it",
    )
    p.add_argument(
        "--reflexes",
        action="store_true",
        help="for functions marked with openpersist.once: when a screen comes back that the model has judged, act at once"
        " instead of asking it again. An experiment",
    )
    p.add_argument(
        "--port", type=int, default=8080, help="where your program connects; 8080 if you leave it out"
    )
    p.add_argument("--folder", type=Path, default=folder(), help="for downloads and saved sessions")
    p.add_argument("--llama-server", metavar="PROGRAM", help="your own llama-server, instead of a download")
    p.add_argument(
        "--origin",
        action="append",
        default=[],
        help="a web page that may connect, such as http://localhost:3000",
    )
    a = p.parse_args(arguments)
    if a.llama_server and not shutil.which(a.llama_server):
        p.error(f"there is no program {a.llama_server}")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        door(os.environ.get("SERVER_KEY", ""))  # a key that is no good is said before a long download
    except ValueError as e:
        p.error(str(e))
    try:
        asyncio.run(_until_stopped(up(a)))
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("Stopped.")
    except Problem as e:
        sys.exit(str(e))
    except httpx.HTTPError as e:
        sys.exit(f"The download failed: {type(e).__name__} {e}. Try again.")
    except OSError as e:
        sys.exit(f"Could not start: {e}")
