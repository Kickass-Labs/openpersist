"""`openpersist up`: the service and a model on this computer, with nothing else to install or start.

The model runs in llama.cpp, which has ready-made programs for Windows, macOS and Linux. The first start downloads
that and the model. Sessions are saved in one file.
"""

import argparse
import asyncio
import ctypes
import hashlib
import logging
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

import httpx

from openpersist.server.app import Service
from openpersist.server.engine import LlamaCpp
from openpersist.server.store import FileStore

log = logging.getLogger(__name__)

BUILD = "b13636"  # of llama.cpp; the one that our tests with real models used
RELEASE = f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{BUILD}"
CONTEXT = (
    14_336  # tokens; room for the prompt that the service builds with 6 frames, and for writing down speech
)
ROOM = 3  # GB beside the model's own that the fast way takes, with some to spare
# At once. The model answers them in turn; more than one is for programs that were just restarted.
SESSIONS = 4
SILENCE = 120  # seconds until the model is asked again; without a good card, one picture can take a minute


class Problem(Exception):
    """Something the person at the computer has to know, in words for them."""


@dataclass(frozen=True)
class Model:
    weights: str | Path  # on Hugging Face, as llama.cpp takes it, or a file that is already here
    download: int  # GB, roughly
    hears: bool | None  # None: llama.cpp says so once it runs


MODELS = {
    "gemma-4-12b": Model("unsloth/gemma-4-12b-it-GGUF:UD-Q4_K_XL", 8, hears=True),
    "gemma-4-e4b": Model("unsloth/gemma-4-E4B-it-GGUF:UD-Q4_K_XL", 6, hears=True),
    "gemma-4-e2b": Model("unsloth/gemma-4-E2B-it-GGUF:UD-Q4_K_XL", 4, hears=True),
    "qwen3.5-9b": Model("unsloth/Qwen3.5-9B-GGUF:Q4_K_M", 7, hears=False),
}


def find(name: str) -> tuple[str, Model]:
    """One of ours by its name, or a .gguf file by its path. Gives what programs call it, and the model."""
    if name in MODELS:
        return name, MODELS[name]
    file = Path(name).expanduser()
    if file.suffix != ".gguf" or not file.is_file():
        raise Problem(
            f"There is no model {name}. Take {', '.join(MODELS)}, or give the path of a .gguf file."
        )
    return file.stem, Model(file.resolve(), 0, hears=None)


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
        big, middle = (24, 16) if self.system == "Darwin" else (15, 8)
        if self.memory >= big:
            return "gemma-4-12b"
        return "gemma-4-e4b" if self.memory >= middle else "gemma-4-e2b"

    def files(self) -> list[str]:
        """Patterns for the files of a llama.cpp release that this computer needs."""
        arch = "arm64" if self.arm else "x64"
        if self.system == "Darwin":
            if not self.arm:
                raise Problem("Macs with an Intel chip are too slow for this.")
            return [r"llama-.*-bin-macos-arm64\.tar\.gz"]
        if self.system == "Windows":
            if self.cuda >= (12, 4):
                version = r"13\.\d+" if self.cuda >= (13, 5) or self.arm else r"12\.\d+"
                name = rf"-bin-win-cuda-{version}-{arch}\.zip"
                return [rf"llama-.*{name}", rf"cudart-llama{name}"]
            if self.arm:
                return [r"llama-.*-bin-win-cpu-arm64\.zip"]
            return [r"llama-.*-bin-win-vulkan-x64\.zip"]  # cards from AMD and Intel, or none
        return [rf"llama-.*-bin-ubuntu-vulkan-{arch}\.tar\.gz"]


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
    kind = re.sub(r"\W+", "-", wanted[0].replace(r"\d+", "").removeprefix("llama-.*-bin-")).strip("-")
    place = home / "llama.cpp" / f"{BUILD}-{kind}"
    if not place.exists():
        place.parent.mkdir(parents=True, exist_ok=True)
        with (
            tempfile.TemporaryDirectory(dir=place.parent) as unfinished,
            httpx.Client(follow_redirects=True, timeout=60) as http,
        ):
            answer = http.get(RELEASE)
            answer.raise_for_status()
            assets = answer.json()["assets"]
            unpacked = Path(unfinished) / "unpacked"
            unpacked.mkdir()
            for pattern in wanted:
                asset = next((a for a in assets if re.fullmatch(pattern, a["name"])), None)
                if asset is None:
                    raise Problem(f"llama.cpp {BUILD} has no program for this computer ({pattern}).")
                _unpack(_download(http, asset, Path(unfinished)), unpacked)
            unpacked.rename(place)  # only now, so that a download that broke off is not taken for a whole one
    name = "llama-server.exe" if computer.system == "Windows" else "llama-server"
    program = next(place.rglob(name), None)
    if program is None:
        raise Problem(f"{place} has no {name}. Delete that folder and try again.")
    return program


def _download(http: httpx.Client, asset: dict, to: Path) -> Path:
    file, checksum = to / asset["name"], hashlib.sha256()
    print(f"Downloading {asset['name']} ({asset['size'] / 1e6:.0f} MB)", flush=True)
    with http.stream("GET", asset["browser_download_url"]) as answer, file.open("wb") as out:
        answer.raise_for_status()
        for chunk in answer.iter_bytes(1 << 20):
            checksum.update(chunk)
            out.write(chunk)
    if asset.get("digest") != f"sha256:{checksum.hexdigest()}":
        raise Problem(f"{asset['name']} did not arrive as it was published. Try again.")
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


def _fast_from(model: Model) -> float:
    """The GB that have to be free for it."""
    own = model.weights.stat().st_size / 1e9 if isinstance(model.weights, Path) else model.download
    return own + ROOM


def command(program: Path | str, model: Model, port: int, free: float) -> list[str]:
    if isinstance(model.weights, Path):
        eyes = next(iter(sorted(model.weights.parent.glob("*mmproj*.gguf"))), None)
        if eyes is None:
            raise Problem(f"To see, {model.weights.name} needs its mmproj file in the same folder.")
        files = ["-m", str(model.weights), "--mmproj", str(eyes)]
    else:
        files = ["-hf", model.weights]
    return [
        *(str(program), *files, "--host", "127.0.0.1", "--port", str(port), "--jinja"),
        # The second place is for writing down speech. In the only one, that would make the model forget the session.
        *("--ctx-size", str(CONTEXT), "--parallel", "2", "--kv-unified"),
        *(FAST if free >= _fast_from(model) else []),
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
        async with httpx.AsyncClient() as http:
            while True:
                with suppress(httpx.HTTPError):
                    if (await http.get(f"{self.url}/health", timeout=5)).status_code == 200:
                        return
                if self._process.poll() is not None:
                    raise Problem(
                        f"The model could not be started:\n{self._last_words()}\nMore in {self.log}"
                    )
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

    def _last_words(self) -> str:
        return "\n".join(self.log.read_text(encoding="utf-8", errors="replace").splitlines()[-8:])


def _weights(home: Path) -> Path:
    return Path(os.environ.get("LLAMA_CACHE") or home / "models")


def _is_here(model: Model, place: Path) -> bool:
    """Whether llama.cpp has downloaded it before. It keeps each model as Hugging Face's own tools do."""
    repository, kind = model.weights.split(":")
    snapshots = place / f"models--{repository.replace('/', '--')}" / "snapshots"
    return any(snapshots.glob(f"*/*{kind}.gguf"))


def _size(place: Path) -> int:
    total = 0
    for file in place.rglob("*"):
        with suppress(OSError):  # a file that was just renamed
            total += 0 if file.is_symlink() or file.is_dir() else file.stat().st_size
    return total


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
async def running(name: str, port: int, home: Path, program: Path | str, origins: list[str], free: float = 0):
    """The service with its model, ready to take sessions."""
    home.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{_free_port()}"
    name, model = find(name)
    process = ModelProcess(command(program, model, int(url.rsplit(":", 1)[1]), free), url, home)
    engine, store = LlamaCpp(url, name), FileStore(home / "sessions.db")
    engine.hears, engine.silence, engine.context = bool(model.hears), SILENCE, CONTEXT
    await store.open()
    try:
        # The port first: if another one is running already, this says so before a long download.
        async with Service([engine], store, max_sessions=SESSIONS, origins=origins).serve("127.0.0.1", port):
            await process.ready()
            if model.hears is None:
                async with httpx.AsyncClient() as http:
                    about = (await http.get(f"{url}/props", timeout=30)).json()
                engine.hears = about.get("modalities", {}).get("audio", False)
            again = asyncio.create_task(process.keep_running())
            try:
                yield
            finally:
                again.cancel()
    finally:
        process.stop()
        await engine.close()
        await store.close()


async def up(a: argparse.Namespace) -> None:
    if _in_use(a.port):  # said before anything is downloaded
        raise Problem(
            f"Port {a.port} is in use, perhaps by another `openpersist up`. Stop that one, or add --port {a.port + 1}."
        )
    _go_before_others()
    computer = this_computer()
    chosen = a.model or computer.model()
    name, model = find(chosen)
    if computer.gpu:
        print(f"{computer.gpu}, {computer.memory:.0f} GB")
    else:
        print("No NVIDIA card found. Another card is used if it can be; without one, answers take very long.")
    program = a.llama_server or await asyncio.to_thread(llama_server, computer, a.folder)
    new = model.download and not _is_here(model, _weights(a.folder))
    download = f" This downloads the model itself, about {model.download} GB, once." if new else ""
    print(f"Starting {name}.{download}", flush=True)
    needed = _fast_from(model)
    if computer.system != "Darwin" and computer.free < needed <= computer.memory:  # on a Mac we only guess
        print(
            f"Answers will start later than they could: {computer.free:.0f} GB of the graphics memory is free, and"
            f" {needed:.0f} would be better. Close other programs and start again to change that.",
            flush=True,
        )
    async with running(chosen, a.port, a.folder, program, a.origin, computer.free):
        print(f"\nReady at ws://127.0.0.1:{a.port} with the model {name}. Ctrl+C stops it.", flush=True)
        await asyncio.Event().wait()


def main(arguments: list[str]) -> None:
    p = argparse.ArgumentParser(
        prog="openpersist up", description="Run openpersist and a model on this computer."
    )
    p.add_argument(
        "--model",
        metavar="MODEL",
        help=f"instead of the one that suits this computer: {', '.join(MODELS)}, or a .gguf file that you have",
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
        asyncio.run(up(a))
    except KeyboardInterrupt:
        print("Stopped.")
    except Problem as e:
        sys.exit(str(e))
    except httpx.HTTPError as e:
        sys.exit(f"The download failed: {type(e).__name__} {e}. Try again.")
    except OSError as e:
        sys.exit(f"Could not start: {e}")
