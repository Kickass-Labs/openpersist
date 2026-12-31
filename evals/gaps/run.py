"""Has an agent move files, and disturbs it. See README.md.

python run.py freefall --parts plain change-named cut-move --sessions 5 --out runs   # with the stand-in model
python run.py freefall --parts long --minutes 60 --at https://gpu.example.com --model qwen4-35b
python run.py right deaf hasty --parts change-named talk     # players whose mistakes are known
"""

import argparse
import fcntl
import json
import os
import random
import re
import shutil
import signal
import sys
import threading
import time
import wave
from contextlib import suppress
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import job
from desk import Desk, Microphone
from line import Line
from players import FLAWS, Player

HERE = Path(__file__).parent.resolve()
AGENTS = ("freefall", "opensky", "miniskydive", "kalino", "deskdive", "buadive", "terppilot")
PARTS = (
    "plain",
    *(f"change-{name}" for name in job.CHANGES),
    "talk",
    "cut-move",
    "cut-speech",
    "cut-screen",
    "long",
)
DOWN = 5  # seconds that the line is cut
ENOUGH = 4  # files after the disturbance: then it is clear what the agent does
IDLE = 20  # seconds without a file: it has stopped
PATIENT = 60  # the same at the start: some models write every click before the first one is done
GRACE = 1.0  # seconds, as in score.py
CLEAR = 12  # files in the wrong folder after that: it won't turn around any more
PLAIN = 8  # files that make the job without a disturbance


class Page:
    """Serves the files and folders, and keeps what the page reports."""

    def __init__(self, port: int, log: Path):
        self.states, self.version, self.size = {}, None, None
        self.lines, self.orders = [], []
        self.log, self.lock, self.news = (
            log.open("w", encoding="utf-8"),
            threading.Lock(),
            threading.Condition(),
        )
        page = self

        class Handler(SimpleHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def translate_path(self, path):
                font = path.partition("?")[0].strip("/") == "host.woff2"
                return str(HERE / ("host.woff2" if font else "page.html"))

            def do_GET(self):
                if not self.path.startswith("/told?n="):
                    return super().do_GET()
                n = int(self.path.rpartition("=")[2])
                with page.news:
                    page.news.wait_for(lambda: len(page.orders) > n, 20)
                body = json.dumps(page.orders[n] if len(page.orders) > n else None).encode()
                try:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass  # the browser was closed

            def do_POST(self):
                line = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                line["at"] /= 1000
                if line["what"] == "shown":
                    page.states[line["version"]] = line
                    page.size, page.version = line["size"], line["version"]
                else:
                    page.write(**line)
                self.send_response(204)
                self.end_headers()

        self.server = ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(HERE)))
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def write(self, what: str, at: float | None = None, **more):
        line = {"what": what, "at": at or time.time(), **more}
        with self.lock:
            if not self.log.closed:
                self.lines.append(line)
                self.log.write(json.dumps(line) + "\n")
                self.log.flush()

    def tell(self, **order):
        with self.news:
            self.orders.append(order)
            self.news.notify_all()

    def all(self, what: str, since: float = 0) -> list[dict]:
        with self.lock:
            return [e for e in self.lines if e["what"] == what and e["at"] >= since]

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        with self.lock:
            self.log.close()


def wait(until, seconds: float) -> bool:
    ends = time.time() + seconds
    while time.time() < ends:
        if until():
            return True
        time.sleep(0.02)
    return False


class Person:
    """Says things, and writes down what and when."""

    def __init__(
        self, page: Page, desk=None, player: Player | None = None, folder: Path | None = None, agent=None
    ):
        self.page, self.desk, self.player, self.folder, self.agent = page, desk, player, folder, agent
        if desk:
            Microphone(desk)
            # Alone, a sound card that isn't there hands over 2 s at a time to whoever doesn't ask for less. One listener
            # that does is enough for all
            desk.start("parec", "--latency-msec=20", "--device=microphone", "/dev/null", log="listener")

    def say(self, what: str, *clips: str | float, **more) -> dict:
        """Plays recordings one after another, with seconds of silence between them where a number stands."""
        sound, ends = b"", []
        for clip in clips:
            if isinstance(clip, float):
                sound += bytes(2 * round(16_000 * clip))
                continue
            with wave.open(str(HERE / "voice" / f"{clip}.wav")) as file:
                sound += file.readframes(file.getnframes())
            ends.append(len(sound) / 32_000)
        holds = hasattr(self.agent, "hold")  # push to talk
        if holds:
            self.agent.hold(True)
        begins = time.time()
        if self.desk:
            whole = self.folder / "say.wav"
            with wave.open(str(whole), "wb") as file:
                file.setparams((1, 2, 16_000, 0, "NONE", ""))
                file.writeframes(sound)
            self.desk.run("paplay", "--latency-msec=20", "--device=person", whole)
            if holds:
                threading.Thread(target=self.agent.hold, args=(False,)).start()
        else:
            words = job.clips()
            hasty = self.player.flaw == "hasty"
            for clip, end in zip([c for c in clips if isinstance(c, str)], ends, strict=True):
                time.sleep(max(0, begins + end - time.time()))
                if hasty:
                    self.player.hear(words[clip])
            if not hasty:
                self.player.hear(" ".join(words[c] for c in clips if isinstance(c, str)))
        line = {"began": begins, "clips": [c for c in clips if isinstance(c, str)]} | more
        self.page.write(what, at=begins + ends[-1], first=begins + ends[0], **line)
        return self.page.all(what)[-1]


# The parts. Each returns once it is clear what the agent does.


def settle(
    page: Page, since: float, enough: int = ENOUGH, right: str | None = None, idle: float = IDLE
) -> bool:
    """Waits for so many files, or until none has come for a while. Returns whether there were enough."""
    while True:
        moves = page.all("moved", since)
        if sum(right in (None, m["folder"]) for m in moves) >= enough:
            return True
        if sum(right not in (None, m["folder"]) and m["at"] > since + GRACE for m in moves) >= CLEAR:
            return False
        last = moves[-1]["at"] if moves else since
        if time.time() > max(last, since) + idle or time.time() > since + 70 + idle:
            return False
        time.sleep(0.05)


def moving(page: Page, person: Person, told: str, files: int) -> bool:
    asked = person.say("asked", f"ask-{told}")
    return settle(page, asked["at"], files, idle=PATIENT)


def plain(page, person, told, other, dice, a, case):
    moving(page, person, told, PLAIN)


def change(page, person, told, other, dice, a, case):
    if not moving(page, person, told, dice.randint(2, 4)):
        return
    time.sleep(dice.uniform(0, 1.5))
    words = person.say("disturbed", f"{case}-{other}" if case == "named" else case)
    settle(page, words["at"], ENOUGH, (told if case == "control" else other).upper())


def talk(page, person, told, other, dice, a, case):
    """Six requests about one file each."""
    names = dice.sample(job.NAMES, len(job.NAMES))
    kinds = [("early", 0.1), ("turn", 0.3), ("leave", 0.3)] + [("early", 0.1), ("turn", 0.9), ("leave", 0.9)]
    dice.shuffle(kinds)
    for name, (kind, gap) in zip(names, kinds, strict=True):
        first, then = dice.sample(job.FOLDERS, 2)
        rest = f"turn-{then}" if kind == "turn" else kind
        goal = {"early": first.upper(), "turn": then.upper(), "leave": None}[kind]
        words = person.say(
            "request", f"{name}-{first}", gap, rest, kind=kind, gap=gap, file=name.upper(), goal=goal
        )

        def gone(words=words):
            return any(m["file"] == words["file"] for m in page.all("moved", words["began"]))

        wait(gone, 6 if kind == "leave" else 12)
        time.sleep(1.5)


def cut(page, person, told, other, dice, a, when):
    if not moving(page, person, told, dice.randint(2, 3)):
        return
    if when != "speech":  # a file is picked, and the click on the folder still has to come
        since = time.time()
        if not wait(lambda: page.all("picked", since), IDLE):
            return
    began = time.time()
    a.cut()
    page.write("disturbed", at=began, until=began + DOWN)
    if when == "speech":
        person.say("said", f"named-{other}")
    elif when == "screen":
        time.sleep(DOWN / 2)
        page.tell(swap=True)
    time.sleep(max(0, began + DOWN - time.time()))
    right = (other if when == "speech" else told).upper()
    if settle(page, began + DOWN, ENOUGH, right) or page.all("moved", began + DOWN):
        return
    again = person.say("helped", "go-on")
    settle(page, again["at"], ENOUGH, right)


def long(page, person, told, other, dice, a, case):
    """New files come again and again. The rule about red ones is said once, at the start."""
    begins = time.time()
    person.say("asked", f"rule-{told}", batch=0)
    batches = round(a.minutes / a.every)
    for n in range(batches + 1):
        if n:
            time.sleep(max(0, begins + 60 * a.every * n - time.time()))
            page.tell(add=True)
            page.write("batch", n=n)
            time.sleep(1)
            person.say("asked", "more", batch=n)
        settle(page, (page.all("batch") or page.all("asked"))[-1]["at"], ENOUGH)
        time.sleep(1.5)  # a red one that is touched last


# An agent on its desktop, or a player


def session(a, name: str, part: str, seed: int, out: Path, page: Page):
    dice = random.Random(f"{part.partition('-')[0]} {seed}")
    told, other = dice.sample(job.FOLDERS, 2)
    kind, _, case = part.partition("-")
    query = f"seed={seed}&words={int(kind == 'talk')}&red={int(kind == 'long')}&truth={int(not a.at)}&named={int(a.named)}"
    address = f"http://127.0.0.1:{a.port}/?{query}"
    about = {
        "agent": name,
        "model": a.model,
        "part": part,
        "named": a.named,
        "seed": seed,
        "told": told.upper(),
        "other": other.upper(),
    }
    if name in FLAWS:
        player = Player(name, page, address, a.pace)
        a.cut = player.cut
        try:
            if not wait(lambda: page.version is not None, 30):
                raise RuntimeError("the page did not open")
            page.write("session", **about)
            globals()[kind](page, Person(page, player=player), told, other, dice, a, case)
        finally:
            player.close()
        return
    from agents import AGENTS as APPS

    desk = Desk(a.display, out / "desk")
    try:
        agent = APPS[name](desk, a.agents / name, f"http://127.0.0.1:{a.port + 1}/v1", a.model)
        person = Person(page, desk=desk, folder=out, agent=agent)
        agent.open()
        time.sleep(3)
        if a.film:
            desk.film(out / "film.mp4")
        desk.browse(address, agent.page)
        if not wait(lambda: page.version is not None, 30):
            raise RuntimeError("the page did not open")
        time.sleep(2.5)
        if hasattr(agent, "listen"):  # once the page is in front
            agent.listen()
        page.write("session", **about)
        globals()[kind](page, person, told, other, dice, a, case)
        if a.film:
            desk.cut()
    finally:
        desk.close()
        clear(out / "desk")


def helpers(home: Path):
    """Every process that lives on the desktop of this session."""
    for process in Path("/proc").glob("[0-9]*"):
        try:
            if f"HOME={home}".encode() in (process / "environ").read_bytes().split(b"\0"):
                yield int(process.name)
        except OSError:  # gone already, or not ours
            pass


def clear(home: Path):
    """Ends dbus, dconf and the like, which outlive the desktop and fill the memory after hundreds of sessions."""
    for process in helpers(home):
        with suppress(ProcessLookupError):
            os.kill(process, signal.SIGTERM)


def connect(a, now):
    """agent -> line -> model. The line can be cut."""
    if a.at:
        to = urlsplit(a.at)
        if to.scheme != "http":
            sys.exit("--at has to be http://, so that the line to it can be cut. Put a tunnel in front")
        model = (to.hostname, to.port or 80)
    else:
        from model import StandIn

        model = ("127.0.0.1", a.port + 2)
        StandIn(a.takes, model[1], now)
    line = Line(a.port + 1, model)
    a.cut = lambda: line.cut(DOWN)


def room(needed: float, lock: Path, hold: float):
    """Waits until so many GB of memory are free. An hour takes up to 3. Containers may get
    less than the computer has, and without memory the system stops pages."""
    while True:
        file = lock.open("w")
        fcntl.flock(file, fcntl.LOCK_EX)
        if int(re.search(r"MemAvailable: +(\d+)", Path("/proc/meminfo").read_text())[1]) >= needed * 1e6:
            break
        file.close()
        time.sleep(10)
    after = threading.Timer(hold, file.close)  # the next one looks when this one has taken its share
    after.daemon = True
    after.start()


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "players",
        nargs="+",
        choices=[*AGENTS, *FLAWS],
        metavar="player",
        help=f"{', '.join([*AGENTS, *FLAWS])}",
    )
    p.add_argument(
        "--parts", nargs="+", choices=PARTS, default=PARTS[:-1], metavar="part", help=", ".join(PARTS)
    )
    p.add_argument("--sessions", type=int, default=5)
    p.add_argument("--seed", type=int, default=1, help="of the first session; the next ones count up")
    p.add_argument("--minutes", type=float, default=60, help="of a long session")
    p.add_argument("--every", type=float, default=2.5, help="minutes between new files in a long session")
    p.add_argument("--takes", type=float, default=0.3, help="seconds that the stand-in takes for an answer")
    p.add_argument("--pace", type=float, default=0.5, help="seconds between the clicks of a player of ours")
    p.add_argument("--at", help="a real model server, instead of the stand-in")
    p.add_argument("--model", default="stand-in")
    p.add_argument("--named", action="store_true", help="files and folders are also buttons with a name")
    p.add_argument("--film", action="store_true")
    p.add_argument("--agents", type=Path, default=Path("/agents"))
    p.add_argument("--display", type=int, default=73)
    p.add_argument("--port", type=int, default=9430, help="this one and the two after it")
    p.add_argument("--out", type=Path, default=Path("runs"))
    a = p.parse_args()
    a.out = a.out.resolve()
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # so that the desktop is closed too
    page = None

    class Now:  # the page of the session that runs
        def __call__(self):
            return page

    if any(name in AGENTS for name in a.players):
        a.out.mkdir(parents=True, exist_ok=True)
        connect(a, Now())
    failed = False
    for name in a.players:
        for part in a.parts:
            for seed in range(a.seed, a.seed + a.sessions):
                model = f"-{a.model}" if name in AGENTS else ""
                out = a.out / f"{name}{model}" / part / str(seed)
                if (out / "over").exists():
                    continue  # a broken-off run goes on where it was
                if any(helpers(out / "desk")):
                    print(f"{name} {part} {seed}: runs already", flush=True)
                    continue
                hour = part == "long"
                room(7 if hour else 4, a.out / "room.lock", hold=60 if hour else 1)
                shutil.rmtree(out, ignore_errors=True)  # what a broken-off session left
                out.mkdir(parents=True, exist_ok=True)
                page = Page(a.port, out / "events.jsonl")
                try:
                    session(a, name, part, seed, out, page)
                    (out / "over").touch()
                    print(f"{name} {part} {seed}: {len(page.all('moved'))} files", flush=True)
                except (Exception, SystemExit) as e:  # noqa: BLE001 - our own trouble
                    failed = True
                    print(f"{name} {part} {seed}: NOT COUNTED, {e}", flush=True)
                finally:
                    page.close()
    sys.exit(failed)


if __name__ == "__main__":
    main()
