"""What a session gains from remembering what the model said is so (`reflexes`), and whether that ever makes it wrong.

    python evals/again.py                                             # a perfect model that takes 0.45 s
    python evals/again.py http://127.0.0.1:8106 --kind llama.cpp      # a real one

A screen of a build server is shown 5 times a second. Its status is "Building", "Queued" or "Ready", and a function
marked with `openpersist.once` has to be called each time that it becomes "Ready". What else moves differs by scene:

- plain:     nothing
- cursor:    a text cursor blinks
- clock:     a clock shows the seconds
- countdown: no status, but a clock that counts down, again and again, and "ready" means that it shows 0:00. What counts is
             where something always changes
- both:      two statuses, and only both of them count. Each is "Ready" by itself first
- percent:   the status is a number that goes up, and sometimes "Failed", before it is "Ready"
- alike:     the status is often "Ready?" too, which doesn't count

`--recordings` plays real apps instead, which `screens.py` has recorded.
"""

import argparse
import asyncio
import base64
import io
import json
import random
import statistics
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import openpersist
from openpersist.server import engine as engines
from openpersist.server.app import Service
from openpersist.server.store import FileStore

FPS = 5
SCENES = {
    "plain": "The status in the box is exactly the word Ready.",
    "cursor": "The status in the box is exactly the word Ready.",
    "clock": "The status in the box is exactly the word Ready.",
    "countdown": "The timer in the box shows 0:00.",
    "percent": "The status in the box is exactly the word Ready.",
    "both": "Both boxes say Ready.",
    "alike": "The status in the box is exactly the word Ready, without a question mark.",
}


def screen(texts: list[str], clock: str = "", cursor: bool = False) -> bytes:
    image = Image.new("RGB", (1280, 720), "#f6f6f6")
    draw, small = ImageDraw.Draw(image), ImageFont.load_default(15)
    for i in range(25):
        draw.text(
            (40, 60 + 24 * i), f"line {i}: some output of the program, {i * 7919 % 1000}", "#333", small
        )
    for i, text in enumerate(texts):
        draw.rectangle((760, 200 + 120 * i, 1100, 280 + 120 * i), outline="#999", width=2)
        draw.text((785, 218 + 120 * i), text, "black", ImageFont.load_default(36))
    draw.text((1170, 10), clock, "black", small)
    if cursor:
        draw.line((500, 640, 500, 658), "black", 2)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=85)
    return out.getvalue()


def script(scene: str, rounds: int) -> list[tuple[bytes, bool]]:
    """Each picture, and whether it is so there."""
    states = []  # what is shown, for how many pictures, and whether it is so
    for _ in range(rounds):
        if scene == "countdown":
            states += [([f"0:{left:02}"], 5, not left) for left in reversed(range(8))] + [
                (["0:07"], 5, False)
            ]
            continue
        wait = [["Building"], ["Queued"]] + [["Ready?"]] * (scene == "alike")
        random.shuffle(wait)
        if scene == "both":
            wait = [["Building", "Building"], ["Ready", "Building"], ["Building", "Ready"]]
            random.shuffle(wait)
        if scene == "percent":
            wait = [[f"{i}{random.randint(0, 9)}%"] for i in range(0, 10, 2)] + [["Failed"]]
        states += [(texts, random.randint(10, 16), False) for texts in wait]
        states.append((["Ready"] * (2 if scene == "both" else 1), 12, True))
    shown = [(texts, so) for texts, long, so in states for _ in range(long)]
    return [
        (
            screen(
                texts,
                f"12:{i // FPS // 60:02}:{i // FPS % 60:02}" if scene == "clock" else "",
                scene == "cursor" and i // 3 % 2 == 0,
            ),
            so,
        )
        for i, (texts, so) in enumerate(shown)
    ]


class Perfect(engines.ModelServer):
    """Knows what is so in each picture, and takes its time."""

    model, hears, takes = "perfect", False, 0.45

    def __init__(self, shown: list[tuple[bytes, bool]]):
        self.so = {base64.b64encode(picture).decode(): so for picture, so in shown}
        self.asked = 0

    async def stream(
        self,
        messages,
        tools,
        customer="",
        session="",
        *,
        must_call=False,
        max_tokens=None,
        one_call=False,
        **_,
    ):
        self.asked += 1
        pictures = [part for part in messages[-1]["content"] if part["type"] == "image_url"]
        await asyncio.sleep(self.takes)
        so = bool(pictures) and self.so[pictures[-1]["image_url"]["url"].partition(",")[2]]
        yield [{"name": "tell_what_is_so", "arguments": json.dumps({"ready": so})}]


def recorded(folder: Path) -> tuple[str, list[tuple[bytes, bool]]]:
    about = json.loads((folder / "so.json").read_text())
    pictures = [(folder / f"{i:04}.jpg").read_bytes() for i in range(len(about["so"]))]
    return about["what"], list(zip(pictures, about["so"], strict=True))


async def play(server: str, shown: list[tuple[bytes, bool]], what: str) -> dict:
    calls, at, now = [], [], 0

    async def ready() -> str:
        calls.append((time.monotonic(), now))
        return "ok"

    tool = replace(openpersist.once(ready), description=what)
    async with openpersist.connect(server=server, instructions="You watch a screen.", tools=[tool]) as live:

        async def listen() -> None:
            async for _ in live:
                pass

        listening = asyncio.create_task(listen())
        await live.see(shown[0][0])
        await live.say("Watch the screen.")
        await asyncio.sleep(1)
        began = time.monotonic()
        for now, (picture, _) in enumerate(shown):
            await asyncio.sleep(max(0, began + now / FPS - time.monotonic()))
            at.append(time.monotonic())
            await live.see(picture)
        await asyncio.sleep(1.5)
        listening.cancel()
        await asyncio.gather(listening, return_exceptions=True)
    starts = [i for i, (_, so) in enumerate(shown) if so and (i == 0 or not shown[i - 1][1])]
    after, wrong = [], [when for when, _ in calls]
    for i in starts:
        end = next((j for j in range(i, len(shown)) if not shown[j][1]), len(shown) - 1)
        mine = [when for when in wrong if at[i] <= when <= at[end] + 1]
        after.append(round(mine[0] - at[i], 3) if mine else None)
        wrong = [when for when in wrong if when not in mine[:1]]
    return {"seconds after": after, "wrong calls": len(wrong), "seconds": round(len(shown) / FPS)}


def middle(times: list[float | None]) -> float | None:
    there = [t for t in times if t is not None]
    return round(statistics.median(there), 3) if there else None


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("url", nargs="?", help="of the model server; without it, a perfect model is played")
    p.add_argument("--kind", choices=["llama.cpp", "vllm"], default="llama.cpp")
    p.add_argument("--model", default="model", help="what the model server calls it")
    p.add_argument("--scenes", default=",".join(SCENES))
    p.add_argument(
        "--recordings", type=Path, help="a folder that screens.py has filled, instead of the scenes"
    )
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--in-full", action="store_true", help="llama.cpp writes each call in full")
    a = p.parse_args()

    async def one(scene: str, reflexes: bool, folder: str) -> dict:
        random.seed(1)
        what, shown = (
            recorded(a.recordings / scene) if a.recordings else (SCENES[scene], script(scene, a.rounds))
        )
        engine = engines.ENGINES[a.kind](a.url, a.model) if a.url else Perfect(shown)
        engine.hears, engine.reflexes = False, reflexes
        if a.in_full:
            engine.fills_in = False
        asked, stream = 0, engine.stream

        def counted(*args, **options):
            nonlocal asked
            asked += 1
            return stream(*args, **options)

        engine.stream = counted
        store = FileStore(Path(folder) / f"{scene}-{reflexes}.db")
        await store.open()
        async with Service([engine], store).serve("127.0.0.1", 0) as server:
            address = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            how = await play(address, shown, what)
        await store.close()
        first, *later = how["seconds after"]
        return {
            "scene": scene,
            "reflexes": reflexes,
            "first time": first,
            "later": middle(later),
            "missed": how["seconds after"].count(None),
            "wrong calls": how["wrong calls"],
            "model asked": asked,
            **how,
        }

    with tempfile.TemporaryDirectory() as folder:
        for scene in sorted(f.name for f in a.recordings.iterdir()) if a.recordings else a.scenes.split(","):
            both = [one(scene, reflexes, folder) for reflexes in (False, True)]
            # A real model would slow itself down.
            for row in [await r for r in both] if a.url else await asyncio.gather(*both):
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
