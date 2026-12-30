"""Downloads for `openpersist up`, as fast as the line allows.

Hugging Face and GitHub give one connection only a part of what most lines can take, so a large file comes over several
at once. A download that breaks off goes on where it was, also after a new start.
"""

import hashlib
import os
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx

AT_ONCE = 8  # connections
PART = 8 << 20  # bytes that one of them gets at a time, which are lost if it is stopped
TRIES = 10  # for each part, with longer and longer pauses: about two minutes without a network
TELL = 5  # seconds between two lines about how far it is; more if it takes long
HUB = "https://huggingface.co"
ASKED = 4  # tries for a question, which take about ten seconds
LONGEST = 20  # seconds between two tries, roughly
PARTLY, PARTS = ".partly", ".parts"  # a file that is not whole yet, and the list of what is there of it


class Failed(Exception):
    """A download that can't be had, in words for people."""


class Stopped(Failed):
    """The program ends."""


@dataclass(frozen=True)
class File:
    url: str
    size: int
    sha256: str
    name: str = ""


class Fetcher:
    """Gets files, several parts at a time, and says how far all of them are together."""

    def __init__(self, say: Callable[[str], None] = lambda text: print(text, flush=True)):
        self._say, self._stop = say, threading.Event()
        self._pool = ThreadPoolExecutor(AT_ONCE, "fetch")
        self._http = httpx.Client(timeout=30, limits=httpx.Limits(max_connections=2 * AT_ONCE))
        self._lock = threading.Lock()
        self._wanted = self._here = 0  # bytes of everything that was asked for so far
        self._began, self._told, self._new = 0.0, 0.0, 0

    def stop(self) -> None:
        """Ends what is still on its way. The next start goes on from there."""
        self._stop.set()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def get(self, file: File, to: Path) -> Path:
        """Downloads it, unless it is here, and gives its place. The name exists only once all of it is there."""
        if to.exists():
            return to
        if self._stop.is_set():
            raise Stopped("stopped")
        to.parent.mkdir(parents=True, exist_ok=True)
        # What is there of it, and which parts those are.
        partly, notes = to.with_name(to.name + PARTLY), to.with_name(to.name + PARTS)
        done = _parts_in(notes) if partly.exists() and partly.stat().st_size == file.size else set()
        if not done:
            notes.unlink(missing_ok=True)
            with partly.open("wb") as out:
                out.truncate(file.size)
        count = max(1, -(-file.size // PART))
        with self._lock:
            if self._wanted == self._here:  # nothing else is on its way
                self._began, self._told, self._new = time.monotonic(), time.monotonic(), 0
            self._wanted += file.size
        for n in done:
            self._count(_length(file, n), new=False)
        address = _Address(self._http, file.url)
        coming: dict[int, Future] = {}
        try:
            for n in range(count):
                if n not in done:
                    coming[n] = self._pool.submit(self._part, address, file, n, partly, notes)
            checksum = hashlib.sha256()
            with partly.open("rb") as written:  # read in order, while later parts are still coming
                for n in range(count):
                    if n in coming:
                        coming[n].result()
                    checksum.update(written.read(_length(file, n)))
        except BaseException:
            for part in coming.values():
                part.cancel()
            for part in coming.values():
                if not part.cancelled():
                    part.exception()  # waits: Windows moves no file that is still written to
            raise
        notes.unlink(missing_ok=True)
        if checksum.hexdigest() != file.sha256:
            partly.unlink()
            raise Failed(f"{file.name or to.name} did not arrive as it was published. Try again.")
        partly.replace(to)
        return to

    def _part(self, address: "_Address", file: File, n: int, partly: Path, notes: Path) -> None:
        start, length = n * PART, _length(file, n)
        got = 0
        for attempt in range(TRIES):
            if self._stop.wait(min(2**attempt, LONGEST) - 1):
                raise Stopped("stopped")
            try:
                headers = {"Range": f"bytes={start + got}-{start + length - 1}"}
                url = address.now()
                with self._http.stream("GET", url, headers=headers) as answer, partly.open("r+b") as out:
                    if answer.status_code in (401, 403, 404, 410):  # such an address holds for an hour or so
                        address.forget(url)
                    answer.raise_for_status()
                    if answer.status_code != 206 and length != file.size:
                        raise Failed(f"{address.host} sends no parts of files")
                    if answer.status_code != 206:
                        self._count(-got)
                        got = 0
                    out.seek(start + got)
                    for chunk in answer.iter_bytes(1 << 18):
                        if self._stop.is_set():
                            raise Stopped("stopped")
                        chunk = chunk[: length - got]
                        out.write(chunk)
                        got += len(chunk)
                        self._count(len(chunk))
                if got == length:
                    with self._lock, notes.open("a") as out:
                        out.write(f"{n}\n")
                    return
                problem = "it broke off"
            except httpx.HTTPError as e:
                problem = str(e) or type(e).__name__
        raise Failed(f"The download of {file.name or file.url} failed: {problem}")

    def _count(self, more: int, new: bool = True) -> None:
        with self._lock:
            self._here += more
            self._new += more if new else 0
            now = time.monotonic()
            left = (self._wanted - self._here) / max(1, self._new) * (now - self._began)
            if now - self._told < max(TELL, (now - self._began + left) / 20) or self._here >= self._wanted:
                return
            self._told = now
            text = f"  {self._here / 1e9:.1f} of {self._wanted / 1e9:.1f} GB, {_in_words(left)} left"
        self._say(text)


class _Address:
    """Where a file really is. Hugging Face leads elsewhere, and refuses those who ask it for that too often."""

    def __init__(self, http: httpx.Client, url: str):
        self._http, self._url, self._found, self._lock = http, url, "", threading.Lock()
        self.host = httpx.URL(url).host

    def now(self) -> str:
        with self._lock:
            if self._found:
                return self._found
            url = self._url
            headers = _key() if url.startswith(_hub()) else {}
            for _ in range(5):
                with self._http.stream("GET", url, headers=headers | {"Range": "bytes=0-0"}) as answer:
                    if not answer.has_redirect_location:
                        answer.raise_for_status()
                        break
                    url, headers = str(httpx.URL(url).join(answer.headers["location"])), {}
            self._found = url
            return url

    def forget(self, url: str) -> None:
        with self._lock:
            if self._found == url:
                self._found = ""


def _length(file: File, n: int) -> int:
    return min(PART, file.size - n * PART)


def _parts_in(notes: Path) -> set[int]:
    try:
        return {int(line) for line in notes.read_text().split("\n")[:-1]}
    except (OSError, ValueError):
        return set()


def so_far(partly: Path) -> int:
    """The bytes that are there of a file that is not whole yet."""
    return len(_parts_in(partly.with_name(partly.name.removesuffix(PARTLY) + PARTS))) * PART


def _in_words(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"


# Models, as llama.cpp looks for them


def _hub() -> str:
    """The same settings that llama.cpp reads, for those who use a mirror."""
    return (os.environ.get("MODEL_ENDPOINT") or os.environ.get("HF_ENDPOINT") or HUB).rstrip("/")


def _key() -> dict[str, str]:
    key = os.environ.get("HF_TOKEN")
    return {"Authorization": f"Bearer {key}"} if key else {}


def _ask(url: str) -> dict:
    for attempt in range(ASKED):
        try:
            answer = httpx.get(url, headers=_key(), timeout=30)
            answer.raise_for_status()
            return answer.json()
        except httpx.HTTPError:  # often 429, for a whole office or VPN that asked a lot
            if attempt == ASKED - 1:
                raise
            time.sleep(min(2 ** (attempt + 1), LONGEST) - 1)


def on_hub(repository: str, commit: str, name: str) -> str:
    return f"{_hub()}/{repository}/resolve/{commit}/{name}"


def files_of(weights: str, helper: bool) -> list[File]:
    """The files that llama.cpp would take for REPOSITORY:KIND: the model, what lets it see and, with `helper`, the
    small model that guesses its next words. If this ever picks others, llama.cpp still gets its own."""
    repository, kind = weights.split(":")
    about = _ask(f"{_hub()}/api/models/{repository}?blobs=true")
    ggufs = {
        f["rfilename"]: f["lfs"] for f in about["siblings"] if "lfs" in f and f["rfilename"].endswith(".gguf")
    }
    token = re.compile(rf"(^|[-./]){re.escape(kind)}[.-]", re.IGNORECASE)
    beside = ("mmproj", "mtp-", "dflash-", "eagle3-", "dspark-", "imatrix")
    models = [name for name in sorted(ggufs) if token.search(name) and not any(b in name for b in beside)]
    if not models:
        return []
    first = models[0]
    if split := re.fullmatch(r"(.+)-\d{5}(-of-\d{5}\.gguf)", first):
        chosen = [name for name in models if name.startswith(split[1]) and name.endswith(split[2])]
    else:
        chosen = [first]
    for word in ["mmproj"] + ["mtp-"] * helper:
        if found := _nearest(first, kind if word == "mtp-" else "", word, sorted(ggufs)):
            chosen.append(found)
    return [
        File(on_hub(repository, about["sha"], name), ggufs[name]["size"], ggufs[name]["sha256"], name)
        for name in chosen
    ]


def _nearest(model: str, kind: str, word: str, names: list[str]) -> str | None:
    """The file with that word that is nearest to the model: in its folder or one above, then of the same kind, then
    with the most similar number of bits."""

    def bits(name: str) -> int:
        found = re.search(r"[-.]([A-Za-z0-9_]+?)(-\d{5}-of-\d{5})?\.gguf$", name)
        number = re.search(r"\d+", found[1]) if found else None
        return int(number[0]) if number else 0

    wanted = int(re.search(r"\d+", kind)[0]) if re.search(r"\d", kind) else bits(model)
    best = None
    for name in names:
        folders = name.split("/")[:-1]
        if word not in name or folders != model.split("/")[:-1][: len(folders)]:
            continue
        same = bool(kind) and f"-{kind}.".lower() in name.lower()
        rank = (-len(folders), not same, abs(bits(name) - wanted))
        if best is None or rank < best[0]:
            best = rank, name
    return best and best[1]


def model(fetcher: Fetcher, weights: str, helper: bool, place: Path) -> None:
    """Puts a model where llama.cpp finds it, in the folders of Hugging Face's own tools."""
    ours = place / f"models--{weights.split(':')[0].replace('/', '--')}"

    def bring(file: File) -> None:
        commit, name = file.url.partition("/resolve/")[2].split("/", 1)
        named = ours / "snapshots" / commit / name
        if named.exists():
            return
        blob = fetcher.get(file, ours / "blobs" / file.sha256)
        named.parent.mkdir(parents=True, exist_ok=True)
        try:
            named.symlink_to(os.path.relpath(blob, named.parent))
        except OSError:  # Windows lets not everyone make links
            blob.replace(named)

    files = files_of(weights, helper)
    with ThreadPoolExecutor(max(1, len(files))) as together:
        list(together.map(bring, files))
