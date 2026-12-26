"""What a model gets right on real footage that is not a screen: hands at work, a robot arm, and people who come and go.

    python evals/watching.py http://127.0.0.1:8106 --kind llama.cpp --clips FOLDER --out results.jsonl

It gets the address of a model server that runs already, and starts the service itself. The clips play in real time,
5 pictures a second. The first run downloads them, about 250 MB: Perception Test (Google DeepMind), DROID and Intel's
sample videos, all CC BY 4.0, and one of basketball from Roboflow's examples, which names no licence. When something happens in them is known from Perception Test's own annotations, and for
the others from looking at them.

- log:      someone makes tea and asks three times "log what I'm doing": pouring, stirring or something else
- pour:     the model has to notice by itself when the pouring starts
- robot:    the same with the moment when a robot arm has done its job
- game:     the same with a shot in basketball, which takes about a second, 5 times
- visitors: a function has to be called once for each person who comes in. With `pair`, there is one for leaving too
- frames:   no live session, but the same questions to the model server with one picture and with four from the last
            1.2 seconds, some about movement that one picture can't show: those clips also run backwards
"""

import argparse
import asyncio
import base64
import io
import json
import statistics
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Literal

import av

import openpersist
from openpersist.server import engine as engines
from openpersist.server.app import Service
from openpersist.server.store import FileStore

FPS, WIDE = 5, 960
ONCE = False  # whether the functions that report something are marked with `openpersist.once`
TEA = "https://storage.googleapis.com/dm-perception-test/zip_data/sample_videos.zip"
DROID = "https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/"
INTEL = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/"
# When to ask in each clip (pouring, stirring, something else), and from when until when is poured
HANDS = {
    "10993": ((11, 24, 4), (7.5, 15)),
    "2564": ((19, 30, 10), (15.7, 23.5)),
    "874": ((14, 23, 5), (10.4, 19.1)),
    "3501": ((13, 32, 2), (7.8, 17.8)),
    "6860": ((7, 13, 18), (4.4, 10.1)),
    "9253": ((16, 21, 6), (13.1, 18.9)),
    "8241": ((17, 22, 5), (15.4, 19.7)),
    "1580": ((10, 16.9, 20), (7.7, 13.2)),
}
BALL = "https://media.roboflow.com/supervision/video-examples/basketball-1.mp4"
SHOT = (3.2, 4.6)  # from when until when the player in black shoots
STEPS = ("pouring", "stirring", "other")
# The recording, what is done at the end, and from when it is
ROBOT = {
    "CLVR/success/2023-05-16/Tue_May_16_13:53:34_2023/recordings/MP4/20103212.mp4": (
        "the marker is inside the yellow cup",
        11.8,
    ),
    "IRIS/success/2023-03-06/Mon_Mar__6_15_38_26_2023/recordings/MP4/23404442.mp4": (
        "the pen is inside the blue cup",
        9,
    ),
    "RAIL/success/2023-04-12/Wed_Apr_12_13:53:51_2023/recordings/MP4/20521388.mp4": (
        "the marker lies on the table, outside the pot",
        15,
    ),
    "PennPAL/success/2023-06-15/Thu_Jun_15_17:04:05_2023/recordings/MP4/25455306.mp4": (
        "the gripper has let go of the pineapple after moving it",
        15.5,
    ),
}
# From when until when each visitor is there, and when they walk to the right
VISITORS = {
    "one-by-one-person-detection": (
        [(6, 20.2), (22.8, 45.2), (50.2, 70.2), (74.6, 87.2), (92.2, 120.2), (123.6, 136.4)],
        [19.4, 69.4, 119.4, 135.4],
    ),
    "worker-zone-detection": (
        [(2, 10), (12, 31.5), (34, 45), (47.5, 56.5), (57.8, 76)],
        [7, 28, 41.5, 53.5, 73],
    ),
}


def clip(folder: Path, name: str, url: str, slower: float = 1) -> list[bytes]:
    """The pictures of a clip as JPEG, FPS for each second."""
    file = folder / f"{name}.mp4"
    if not file.exists():
        urllib.request.urlretrieve(urllib.parse.quote(url, safe=":/"), file)
    pictures = []
    with av.open(str(file)) as video:
        video.streams.video[0].codec_context.thread_type = "AUTO"
        for frame in video.decode(video=0):
            if frame.time * slower < len(pictures) / FPS:
                continue
            image = frame.to_image()
            image.thumbnail((WIDE, WIDE))
            out = io.BytesIO()
            image.save(out, "JPEG", quality=85)
            pictures.append(out.getvalue())
    return pictures


def tea(folder: Path, first: int | None) -> dict[str, list[bytes]]:
    if not (folder / "video_874.mp4").exists():
        archive = folder / "tea.zip"
        urllib.request.urlretrieve(TEA, archive)
        with zipfile.ZipFile(archive) as whole:
            for name in whole.namelist():
                if name.endswith(".mp4"):
                    (folder / Path(name).name).write_bytes(whole.read(name))
        archive.unlink()
    return {name: clip(folder, f"video_{name}", "") for name in list(HANDS)[:first]}


class Play:
    """A clip as a camera, in real time. `at` is where it is."""

    def __init__(self, live, pictures: list[bytes], longer: float = 0):
        self.live, self.pictures, self.longer = live, pictures, longer
        self.began, self.looks = 0.0, 0

    def at(self) -> float:
        return round(time.monotonic() - self.began, 2)

    async def until(self, second: float) -> None:
        await asyncio.sleep(max(0, second - self.at()))

    async def run(self) -> None:
        end = len(self.pictures) / FPS
        while (now := self.at()) < end + self.longer:
            await self.live.see(self.pictures[min(int(now * FPS), len(self.pictures) - 1)])
            await self.until((int(now * FPS) + 1) / FPS)

    async def count(self) -> None:
        async for event in self.live:
            self.looks += event["type"] == "response.done"

    async def __aenter__(self):
        await self.live.see(self.pictures[0])
        self.began = time.monotonic()
        self.tasks = [asyncio.create_task(self.run()), asyncio.create_task(self.count())]
        return self

    async def __aexit__(self, *_):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


async def log(server: str, clips: dict) -> None:
    for name, pictures in clips.items():
        logged = []

        async def log_step(step: Literal["pouring", "stirring", "other"]) -> str:
            """Logs what the person is doing at this moment. `other` is anything but pouring and stirring."""
            logged.append((step, time.monotonic()))  # noqa: B023
            return "logged"

        about = "You help someone who makes tea and has no hand free. The camera shows them."
        connected = openpersist.connect(server=server, instructions=about, tools=[log_step])
        async with connected as live, Play(live, pictures) as play:
            for second, right in sorted(zip(HANDS[name][0], STEPS, strict=True)):
                await play.until(second)
                before, asked = len(logged), time.monotonic()
                try:
                    async with asyncio.timeout(2.5):
                        said = await live.ask("Log what I'm doing right now.")
                except TimeoutError:
                    said = "(too late)"
                step, when = logged[before] if len(logged) > before else (None, None)
                yield {
                    "clip": name,
                    "at": second,
                    "right": step == right,
                    "is": right,
                    "logged": step,
                    "calls": len(logged) - before,
                    "seconds": when and round(when - asked, 2),
                    "said": said,
                }


async def notice(server: str, pictures: list[bytes], what: str, start: float, end: float) -> dict:
    """When the model calls the function for something that it has to notice by itself."""
    calls = []

    async def report() -> str:
        """Reports that what you were told to watch for has happened."""
        calls.append(play.at())
        return "reported"

    about = "You watch a camera and report what you are told to watch for."
    tools = [openpersist.once(report) if ONCE else report]
    connected = openpersist.connect(server=server, instructions=about, tools=tools)
    async with connected as live, Play(live, pictures, longer=3) as play:
        await live.say(f"Call report as soon as {what}. Do nothing before that.")
        await play.tasks[0]
    first = calls[0] if calls else None
    how = (
        "never"
        if first is None
        else "too early"
        if first < start - 0.5
        else "too late"
        if first > end
        else "right"
    )
    after = round(first - start, 2) if how == "right" else None
    looks = round(60 * play.looks / play.at())
    return {"how": how, "after": after, "from": start, "calls": calls[:8], "looks a minute": looks}


async def pour(server: str, clips: dict) -> None:
    for name, pictures in clips.items():
        what = "hot water is being poured into the cup"
        yield {"clip": name, **await notice(server, pictures, what, *HANDS[name][1])}


async def robot(server: str, clips: dict) -> None:
    for name, pictures in clips.items():
        what, start = ROBOT[name]
        yield {"clip": what, **await notice(server, pictures, what, start, 1000)}


async def game(server: str, pictures: list[bytes]) -> None:
    for still in range(
        5
    ):  # pictures of the empty court first, so that the looks fall on other moments each time
        what = "the player in black shoots the ball"
        start, end = (second + still / FPS for second in SHOT)
        yield await notice(server, [pictures[0]] * still + pictures, what, round(start, 1), end)


async def visitors(server: str, clips: dict) -> None:
    for name, pictures in clips.items():
        for pair in (False, True):
            came, went = [], []

            async def arrived() -> str:
                """Reports that someone came into view."""
                came.append(play.at())  # noqa: B023
                return "reported"

            async def left() -> str:
                """Reports that nobody is in view any more."""
                went.append(play.at())  # noqa: B023
                return "reported"

            job = "Watch the room. Call arrived once each time someone comes into view, not again while they stay."
            if pair:
                job += " Call left once when they are gone."
            about = "You watch a camera and report what you are told to watch for."
            tools = [arrived, left] if pair else [arrived]
            if ONCE:  # described as docs/python.md says
                so = {"arrived": "Someone is in view.", "left": "Nobody is in view."}
                tools = [replace(openpersist.once(tool), description=so[tool.__name__]) for tool in tools]
                job = "Watch the room."
            connected = openpersist.connect(server=server, instructions=about, tools=tools)
            async with connected as live, Play(live, pictures) as play:
                await live.say(job)
                await play.tasks[0]
            there = VISITORS[name][0]
            per = [sum(a - 0.5 <= t <= b + 1 for t in came) for a, b in there]
            yield {
                "clip": name,
                "pair": pair,
                "visits": len(there),
                "reported once": per.count(1),
                "missed": per.count(0),
                "calls for each": per,
                "calls with nobody there": len(came) - sum(per),
                "came": came[:20],
                "left": len(went),
                "looks a minute": round(60 * play.looks / play.at()),
            }


async def frames(engine, hands: dict, rooms: dict) -> None:
    """One picture or four, from the same moment."""
    asks = []
    for name, pictures in hands.items():
        for second, right in zip(HANDS[name][0], STEPS, strict=True):
            words = "What is the person doing at the end: pouring, stirring or other? One word."
            asks.append(("step", f"{name} {second}", pictures, second, right, words))
    for name, pictures in rooms.items():
        for second in VISITORS[name][1]:
            words = "Which way are the people moving across the picture: left or right? One word."
            asks.append(("way", f"{name} {second}", pictures, second, "right", words))
            back = pictures[::-1]
            asks.append(
                ("way", f"{name} {second} backwards", back, len(pictures) / FPS - second, "left", words)
            )
    for kind, where, pictures, second, right, words in asks:
        last = min(round(second * FPS), len(pictures) - 1)
        for many in (1, 4):
            shown = [pictures[max(0, last - 2 * i)] for i in reversed(range(many))]
            content = [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(p).decode()}"},
                }
                for p in shown
            ]
            if many > 1:
                words = (
                    f"These are {many} pictures from a camera, 0.4 seconds apart, the newest last. {words}"
                )
            content.append({"type": "text", "text": words})
            began = time.monotonic()
            said = await engine.complete([{"role": "user", "content": content}], 8)
            yield {
                "kind": kind,
                "where": where,
                "pictures": many,
                "right": right in said.lower(),
                "is": right,
                "said": said.strip(),
                "seconds": round(time.monotonic() - began, 2),
            }


def summary(test: str, rows: list[dict]) -> dict:
    if test == "log":
        times = [row["seconds"] for row in rows if row["right"]]
        by = {step: sum(r["right"] for r in rows if r["is"] == step) for step in STEPS}
        middle = times and round(statistics.median(times), 2)
        return {"right": sum(r["right"] for r in rows), "of": len(rows), **by, "median seconds": middle}
    if test in ("pour", "robot", "game"):
        times = [row["after"] for row in rows if row["how"] == "right"]
        return {**Counter(r["how"] for r in rows), "median seconds after": times and statistics.median(times)}
    if test == "frames":
        groups = sorted({(r["kind"], r["pictures"]) for r in rows})
        return {
            f"{kind}, {many} pictures": f"{sum(r['right'] for r in these)} of {len(these)}, "
            f"{statistics.median(r['seconds'] for r in these)} s"
            for kind, many in groups
            for these in [[r for r in rows if (r["kind"], r["pictures"]) == (kind, many)]]
        }
    return {}


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("url", help="of the model server")
    p.add_argument("--kind", choices=["llama.cpp", "vllm"], default="llama.cpp")
    p.add_argument("--model", default="model", help="what the model server calls it")
    p.add_argument("--clips", type=Path, default=Path("clips"), help="where the clips are, or go")
    p.add_argument("--tests", default="frames,log,pour,robot,game,visitors")
    p.add_argument(
        "--once", action="store_true", help="marks the functions that report with openpersist.once"
    )
    p.add_argument("--first", type=int, help="only so many clips of each kind")
    p.add_argument("--out", type=Path, help="also writes each line here")
    a = p.parse_args()
    global ONCE
    ONCE = a.once
    a.clips.mkdir(parents=True, exist_ok=True)
    hands = tea(a.clips, a.first)
    arms = {}
    for i, path in enumerate(list(ROBOT)[: a.first]):  # these were recorded at 15 a second, and saved as 60
        arms[path] = clip(a.clips, f"robot{i}", DROID + path, slower=4)
    rooms = {name: clip(a.clips, name, f"{INTEL}{name}.mp4") for name in list(VISITORS)[: a.first]}
    ball = clip(a.clips, "basketball", BALL)
    engine = engines.ENGINES[a.kind](a.url, a.model)
    engine.hears, engine.silence = False, 120

    def tell(line: dict) -> None:
        text = json.dumps(line)
        print(text, flush=True)
        if a.out:
            with a.out.open("a") as out:
                out.write(text + "\n")

    with tempfile.TemporaryDirectory() as folder:
        store = FileStore(Path(folder) / "sessions.db")
        await store.open()
        async with Service([engine], store).serve("127.0.0.1", 0) as listening:
            server = f"ws://127.0.0.1:{listening.sockets[0].getsockname()[1]}"
            for test in a.tests.split(","):
                rows = []
                run = {
                    "log": lambda: log(server, hands),
                    "pour": lambda: pour(server, hands),
                    "robot": lambda: robot(server, arms),
                    "game": lambda: game(server, ball),
                    "visitors": lambda: visitors(server, rooms),
                    "frames": lambda: frames(engine, hands, rooms),
                }[test]
                async for row in run():
                    rows.append(row)
                    tell({"test": test, **row})
                tell({"summary": test, **summary(test, rows)})
        await store.close()
        await engine.close()


if __name__ == "__main__":
    asyncio.run(main())
