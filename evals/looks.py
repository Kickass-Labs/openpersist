"""How long one look takes, and how often it is right: for a model, a size of its pictures, and with or without `--fill-in`.

    python evals/screens.py recordings
    python evals/looks.py http://127.0.0.1:8106 --recordings recordings --fill-in

- so:    screens of real apps, half of them such that something is so. The model says whether it is
- click: a drawn window with six buttons at new places each time. The model is told which one to click

Looks follow each other at once, so the graphics card doesn't rest in between; `resting.py` is about that.
"""

import argparse
import asyncio
import base64
import io
import json
import random
import statistics
import time
from pathlib import Path

from again import recorded
from PIL import Image, ImageDraw, ImageFont

from openpersist.server.conversation import LOOK_TOOL, REPORTS
from openpersist.server.engine import LlamaCpp

BUTTONS = ("Save", "Open", "Print", "Delete", "Search", "Settings", "Undo", "Share", "Export", "Close")
WIDTH, HEIGHT = 1280, 720


def as_url(picture: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(picture).decode()


def message(picture: bytes, words: str) -> list[dict]:
    content = [
        {"type": "image_url", "image_url": {"url": as_url(picture)}},
        {"type": "text", "text": words},
    ]
    return [{"role": "system", "content": "You watch a screen."}, {"role": "user", "content": content}]


def tool(name: str, description: str, kinds: dict) -> dict:
    parameters = {
        "type": "object",
        "properties": kinds,
        "required": list(kinds),
        "additionalProperties": False,
    }
    return {"name": name, "description": description, "parameters": parameters}


def screens(folder: Path, many: int) -> list:
    """As many in which it is so as others, and those spread over the whole recording."""
    looks = []
    for scene in sorted(f for f in folder.iterdir() if f.is_dir()):
        what, shown = recorded(scene)
        so = LOOK_TOOL | {
            "parameters": tool("", "", {"ready": {"type": "boolean", "description": what}})["parameters"]
        }
        for wanted in (True, False):
            # Not where it changes: there the page may have said it a moment before or after the picture.
            these = [
                picture
                for i, (picture, is_so) in enumerate(shown)
                if all(near == wanted for _, near in shown[max(0, i - 2) : i + 3]) and is_so == wanted
            ]
            for picture in these[:: max(1, len(these) // (many // 2))][: many // 2]:
                looks.append((scene.name, message(picture, REPORTS.format(others="")), [so], wanted))
    return looks


def windows(many: int) -> list:
    looks, chance = [], random.Random(3)
    whole = {"type": "integer"}
    # Models say where something is in thousandths of the picture, whatever its size.
    tools = [
        tool("click", "Click at a point of the screen, from 0 to 1000 each way.", {"x": whole, "y": whole}),
        tool("scroll", "Scroll down, if what is wanted can't be seen.", {"by": whole}),
        tool("wait", "Do nothing yet, if the screen is still loading.", {}),
    ]
    for _ in range(many):
        image = Image.new("RGB", (WIDTH, HEIGHT), "#f4f4f4")
        draw, places = ImageDraw.Draw(image), {}
        cells = chance.sample([(x, y) for x in range(5) for y in range(6)], 6)
        for name, (column, row) in zip(chance.sample(BUTTONS, 6), cells, strict=True):
            x, y = 60 + 240 * column + chance.randint(0, 60), 50 + 110 * row + chance.randint(0, 50)
            places[name] = (x, y, x + 130, y + 44)
            draw.rounded_rectangle(places[name], 8, "#ffffff", "#888888", 2)
            draw.text((x + 20, y + 10), name, "#222222", ImageFont.load_default(20))
        out = io.BytesIO()
        image.save(out, "JPEG", quality=85)
        wanted = chance.choice(list(places))
        looks.append(("click", message(out.getvalue(), f"Click the button {wanted}."), tools, places[wanted]))
    return looks


def right(call: dict | None, wanted) -> bool:
    if not call:
        return False
    given = json.loads(call["arguments"])
    if isinstance(wanted, bool):
        return given.get("ready") == wanted
    if call["name"] != "click":
        return False
    x, y = given["x"] * WIDTH / 1000, given["y"] * HEIGHT / 1000
    return wanted[0] <= x <= wanted[2] and wanted[1] <= y <= wanted[3]


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("--recordings", type=Path)
    p.add_argument("--many", type=int, default=40, help="looks of each kind")
    p.add_argument("--fill-in", action="store_true")
    p.add_argument("--name", default="", help="what the lines are called")
    p.add_argument("--save", type=Path, help="where each answer goes, to compare two settings")
    a = p.parse_args()
    engine = LlamaCpp(a.url, "model")
    engine.fills_in = a.fill_in
    looks = (screens(a.recordings, a.many) if a.recordings else []) + windows(a.many)
    results, said = {}, []
    for kind in dict.fromkeys(look[0] for look in looks):
        mine = [look for look in looks if look[0] == kind]
        random.Random(1).shuffle(mine)
        # The first looks are not counted: they load the model, and show how it writes its calls.
        for i, (_, messages, tools, wanted) in enumerate([*mine[:3], *mine]):
            started = time.monotonic()
            parts = [part async for part in engine.stream(messages, tools)]
            took = time.monotonic() - started
            await asyncio.gather(*engine._making)
            call = next((part[0] for part in parts if isinstance(part, list)), None)
            if i >= 3:
                results.setdefault(kind, []).append((took, right(call, wanted)))
                said.append([kind, i - 3, call, round(took, 4), right(call, wanted)])
    await engine.close()
    for kind, rows in results.items():
        times = sorted(took for took, _ in rows)
        print(
            json.dumps(
                {
                    "name": a.name,
                    "kind": kind,
                    "median": round(statistics.median(times), 3),
                    "90%": round(times[int(0.9 * len(times))], 3),
                    "right": sum(ok for _, ok in rows),
                    "of": len(rows),
                }
            ),
            flush=True,
        )
    if a.save:
        a.save.write_text("\n".join(map(json.dumps, said)))


if __name__ == "__main__":
    asyncio.run(main())
