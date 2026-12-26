"""Opensky as it comes, against the same Opensky connected to openpersist. Like with_and_without.py, for another agent.

    python opensky.py OPENSKY --side alone --engine http://127.0.0.1:8200 --meter FILE --out alone.jsonl \
        --freefall FREEFALL --ws node_modules/ws

Opensky's own code decides what the model gets and what is done with its answer (opensky.js). The screen is the same
practice app as for Freefall, whose clone is needed for that. Opensky sends pictures only, and points at places in them.

Alone, it asks a server of your own over HTTP, one request for each step. With openpersist, its live mode does. In both,
it sends one new picture for each step. Its own instructions differ, though: alone, it is told to do several steps at once,
and it can ask for a close-up.
"""

import argparse
import asyncio
import base64
import json
import math
import sys
import tempfile
import time
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw
from with_and_without import AFTER, TASKS, away, practice_app, taken

# What Opensky shows while it works, and not an answer of the model.
ITS_OWN = ("Looking", "Thinking", "Listening")
CLICKS = ("click", "double_click", "right_click")
DESKTOP = (1440, 810)  # Opensky makes no picture larger. In one of only the app, Gemma 4 pointed too low
# What the real app does when a step changed nothing (after() and before() in app/controls/guard.js), in short.
NO_CHANGE = "No visible change. Inspect the next image. Do not repeat this input or assume it worked."
NO_CLICK = (
    "No visible change near the click. Inspect the new image for effects elsewhere. Do not repeat the click or "
    "assume it worked."
)
BLOCKED = "Paused · That action had no visible effect."
WINDOW = (284, 130)  # where the app is on it
ACTS = {*CLICKS, "type", "press", "scroll", "open"}


def as_url(image, quality=78):
    file = BytesIO()
    image.save(file, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(file.getvalue()).decode()


class Screen:
    """What Opensky's window and its hands on the screen would be."""

    def __init__(self, bench, node, task):
        self.bench, self.node, self.app = bench, node, practice_app(bench)
        self.asked, self.goal, self.at = TASKS[task]
        self.answer = task == "answer"
        self.times: dict[str, float] = {}
        self.acted, self.too_much, self.said, self.ended = [], [], [], {}
        self.too_early = False
        self.failed: list[tuple] = []  # steps that changed nothing, until one does
        self.done, self.stopped = asyncio.Event(), asyncio.Event()

    def mark(self, what):
        self.times.setdefault(what, time.monotonic())

    async def tell(self, **message):
        self.node.stdin.write(json.dumps(message).encode() + b"\n")
        await self.node.stdin.drain()

    def look(self):
        if self.answer:
            reached = any("no search yet" in text.lower() for text in self.said)
        else:
            reached = all(getattr(self.app, name) == value for name, value in self.goal.items())
        if reached and not self.done.is_set():
            self.too_early = bool(self.at) and not self.app.status.startswith("Ready")
            self.mark("done")
            self.done.set()

    def desktop(self):
        screen = Image.new("RGB", DESKTOP, (52, 84, 120))
        (x, y), app = WINDOW, self.app.draw()
        draw = ImageDraw.Draw(screen)
        draw.rectangle((x, y - 28, x + app.width - 1, y), fill=(210, 210, 210))
        draw.text((x + 12, y - 20), "Fixture", fill=(0, 0, 0))
        screen.paste(app, WINDOW)
        return screen

    def close_up(self, box):
        """The edges are rounded inwards, as in Opensky's screen-sample.js."""
        (width, height), screen = DESKTOP, self.desktop()
        left, top = math.ceil(box["x"] * width / 1000), math.ceil(box["y"] * height / 1000)
        right = (box["x"] + box["w"]) * width // 1000
        bottom = (box["y"] + box["h"]) * height // 1000
        region = {
            "x": left * 1000 / width,
            "y": top * 1000 / height,
            "w": (right - left) * 1000 / width,
            "h": (bottom - top) * 1000 / height,
        }
        shown = {"frame": as_url(screen), "image": as_url(screen.crop((left, top, right, bottom)), 92)}
        return shown | {"region": region, "bounds": {"width": width, "height": height}}

    async def carry_out_all(self, steps):
        for i, step in enumerate(steps):
            action = step["action"]
            if action not in ACTS:
                await self.carry_out(step)
                continue
            # Typing again after typing changed nothing is always stopped, and so is the same click or key.
            here = (round(step.get("x") or 0, -1), round(step.get("y") or 0, -1))
            what = (
                ("type",)
                if action == "type"
                else (action, *(here if action in CLICKS else [step.get("text")]))
            )
            if what in self.failed or len(self.failed) >= 3:
                return {"error": BLOCKED}
            before = self.app.draw().tobytes()
            await self.carry_out(step)
            if self.app.draw().tobytes() != before:
                self.failed = []
            elif action not in CLICKS:
                self.failed.append(what)
                return {"said": NO_CHANGE}  # the steps after it are not sent
            elif i == len(steps) - 1:
                self.failed.append(what)
                return {"said": NO_CLICK}
        return {"said": ""}

    async def carry_out(self, step):
        action, text = step["action"], step.get("text", "")
        await asyncio.sleep(0.4 if action == "wait" else 0.02)  # Opensky's own wait takes as long
        if action in ACTS:
            self.mark("first")
            (self.too_much if self.done.is_set() else self.acted).append(step)
        if action in CLICKS and step.get("x") is not None:
            x = step["x"] * DESKTOP[0] / 1000 - WINDOW[0]
            y = step["y"] * DESKTOP[1] / 1000 - WINDOW[1]
            self.app.apply(f"click {round(x)} {round(y)}")
        elif action == "type":
            self.app.apply(f'type "{text}"')
        elif action == "press" and text == "primary+a":
            self.app.query = ""  # what is typed next takes the place of everything in the field
        elif action == "press" and text == "backspace":
            self.app.query = self.app.query[:-1]
        elif action == "press":
            self.app.apply(f"press {text}")
        elif action == "scroll":
            self.app.apply("scroll")
        self.look()

    async def listen(self):
        async for line in self.node.stdout:
            message = json.loads(line)
            if "frame" in message:
                await self.tell(id=message["id"], image=as_url(self.desktop()))
            elif "zoom" in message:
                await self.tell(id=message["id"], shot=self.close_up(message["zoom"]))
            elif "act" in message:
                result = await self.carry_out_all(message["act"])
                await asyncio.sleep(0.055)  # Opensky lets the screen settle before the next picture
                await self.tell(id=message["id"], **result)
            elif "status" in message or "done" in message:
                text = message.get("done") or message.get("status") or ""
                if not text.startswith(ITS_OWN):
                    self.mark("said")
                    self.said.append(text)
                    self.look()
                if "done" in message:
                    self.ended["done"] = text
                    self.mark("ended")
                    self.stopped.set()
            elif "error" in message:
                self.ended["error"] = message["error"]
                self.mark("ended")
                self.stopped.set()


async def once(bench, a, task):
    where = f"{a.engine}" if a.side == "alone" else str(a.live)
    program = ("node", Path(__file__).with_name("opensky.js"), a.opensky, a.ws, a.side, where, a.model)
    pipe = asyncio.subprocess.PIPE
    node = await asyncio.create_subprocess_exec(*map(str, program), stdin=pipe, stdout=pipe, limit=8 << 20)
    s, jobs = Screen(bench, node, task), []
    jobs.append(asyncio.create_task(s.listen()))
    if s.at:
        s.app.status = "Working, please wait"
    await asyncio.sleep(2)  # the program starts, and the live connection opens
    began = time.time()
    s.mark("asked")
    await s.tell(ask=s.asked)

    async def later(seconds, what):
        await asyncio.sleep(seconds)
        await what()

    async def ready():
        s.app.status = "Ready"
        s.mark("ready")

    async def nearly():
        s.app.status = "Working, 80 percent done"

    if s.at:
        jobs.append(asyncio.create_task(later(s.at, ready)))
    if task == "wait on":
        jobs.append(asyncio.create_task(later(s.at / 2, nearly)))
    if a.away:
        jobs.append(asyncio.create_task(later(a.away_after, away(a))))
    waits = {asyncio.create_task(s.done.wait()), asyncio.create_task(s.stopped.wait())}
    await asyncio.wait(waits, timeout=a.timeout + s.at, return_when=asyncio.FIRST_COMPLETED)
    until = time.time()
    await asyncio.sleep(AFTER)
    for job in (*waits, *jobs):
        job.cancel()
    node.kill()
    await node.wait()
    await asyncio.sleep(0.5)  # until the meter has written down what the end broke off
    since = s.times["ready"] if s.at and "ready" in s.times else s.times["asked"]
    late = lambda what: round(s.times[what] - since, 3) if what in s.times else None
    return {
        "side": a.side,
        "task": task,
        "right": s.done.is_set() and not s.too_early,
        "too early": s.too_early,
        "first": late("said" if s.answer else "first"),
        "done": late("done"),
        "ended": late("ended"),
        "acted": s.acted,
        "too much": s.too_much,
        "said": s.said[-1:],
        "how it ended": s.ended,
        **taken(a.meter, began, until + AFTER),
    }


async def main(a):
    root = Path(a.freefall).resolve()
    sys.path[:0] = [str(root / "src"), str(root / "scripts")]
    import bench_speed as bench

    bench.isolate(Path(tempfile.mkdtemp()))
    names = [t.strip() for t in a.tasks.split(",")]
    with open(a.out, "a", encoding="utf-8", buffering=1) as out:  # noqa: ASYNC230
        for task in names:
            result = await once(bench, a, task)
            out.write(json.dumps(result) + "\n")
            print(json.dumps({k: v for k, v in result.items() if k != "requests in turn"}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("opensky")
    p.add_argument("--side", choices=["alone", "openpersist"], required=True)
    p.add_argument("--engine", required=True, help="meter.py's address")
    p.add_argument("--freefall", required=True, help="a clone of Freefall, for its practice app")
    p.add_argument("--ws", required=True, help="the folder of the ws package that Opensky uses")
    p.add_argument("--model", default="gemma-4-12b")
    p.add_argument("--live", type=int, default=8080, help="openpersist's port")
    p.add_argument("--meter", required=True, help="the file that meter.py writes")
    p.add_argument("--out", required=True)
    p.add_argument("--tasks", default="search,click,open,menu,answer")
    p.add_argument("--timeout", type=float, default=60)
    p.add_argument("--away", type=float, default=0)
    p.add_argument("--away-after", type=float, default=0.3)
    asyncio.run(main(p.parse_args()))
