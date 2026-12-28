"""Does a model work as well with more of its last screens in view? Each step costs time if an older one is taken away,
because all that came after it is read again.

    python evals/steps.py http://127.0.0.1:8106                    # llama.cpp
    python evals/steps.py http://127.0.0.1:8106 --most 3,6 --rounds 10

It works through seven kinds of tasks, with real sessions and the pictures that `watch` sends:

- game:  2048, 40 moves. Good is a move that changes the board
- ticks: tick eight boxes of a list, one at a time, and stop. A second press takes a tick away again
- pages: press "Next" 12 times. The button is somewhere else after each press. Good is a press that hits it
- count: press "+" until the number is right, and stop. Good is a round that ends at that number, without a press too many
- carry: type a number on a later page that was shown on the first. Good is the right number
- form:  read ten facts on one page and type them into a form on the next, with each screen sent as a message. Good is a
         field that is right
- several: the same, but the model gives a list of steps, only the first is done, and the result doesn't name it

`--most 3` takes the oldest screen away at each step, and 6 takes several at once when there are six.
"""

import argparse
import asyncio
import base64
import inspect
import io
import json
import random
import statistics
import tempfile
import time
from pathlib import Path
from typing import ClassVar

import websockets
from PIL import Image, ImageDraw, ImageFont

import openpersist
from openpersist.server.app import Service
from openpersist.server.engine import ENGINES
from openpersist.server.store import FileStore

FONT = ImageFont.load_default


def png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


class Game:
    """The rules that the 2048 demo gives its model."""

    asks = "Take over and keep playing."
    instructions = """Play 2048 on the pictured board. Use left, right, up or down for one move.
Keep calling them one step at a time using the new board until stopped. Alternate between down and left. When both of
them left the board unchanged, move right once, or up if right changes nothing either, and then go on with down and left."""
    moves = 40

    def __init__(self, seed: int):
        self.random = random.Random(seed)
        self.board = [[0] * 4 for _ in range(4)]
        self.good, self.steps, self.over = 0, 0, asyncio.Event()
        self._add(), self._add()

    def _add(self) -> None:
        row, column = self.random.choice([(r, c) for r in range(4) for c in range(4) if not self.board[r][c]])
        self.board[row][column] = 2 if self.random.random() < 0.9 else 4

    def _slid(self, line: list[int]) -> list[int]:
        tiles, out = [n for n in line if n], []
        while tiles:
            n = tiles.pop(0)
            if tiles and tiles[0] == n:
                n += tiles.pop(0)
            out.append(n)
        return out + [0] * (4 - len(out))

    def _after(self, way: str) -> list[list[int]]:
        across = way in ("left", "right")
        lines = self.board if across else [list(line) for line in zip(*self.board, strict=True)]
        turn = -1 if way in ("right", "down") else 1
        lines = [self._slid(line[::turn])[::turn] for line in lines]
        return lines if across else [list(line) for line in zip(*lines, strict=True)]

    def _press(self, way: str) -> str:
        if self.steps >= self.moves:
            return "stopped"
        self.steps += 1
        after = self._after(way)
        changed = after != self.board
        if changed:
            self.board, self.good = after, self.good + 1
            self._add()
        if self.steps == self.moves or all(
            self._after(w) == self.board for w in ("left", "right", "up", "down")
        ):
            self.over.set()
        return "moved" if changed else "no change"

    def tools(self):
        def arrow(way):
            async def press():
                return self._press(way)

            press.__name__ = way
            press.__doc__ = f"Press the {way} arrow key to slide the tiles. The updated board follows."
            return press

        return [arrow(way) for way in ("left", "right", "up", "down")]

    def picture(self) -> bytes:
        image = Image.new("RGB", (500, 500), "#bbada0")
        draw = ImageDraw.Draw(image)
        for r, row in enumerate(self.board):
            for c, n in enumerate(row):
                x, y = 15 + 121 * c, 15 + 121 * r
                color = "#cdc1b4" if not n else ("#eee4da" if n < 8 else "#f2b179" if n < 64 else "#edcf72")
                draw.rounded_rectangle((x, y, x + 106, y + 106), 6, color)
                if n:
                    draw.text((x + 53, y + 53), str(n), "#776e65", FONT(44 if n < 1000 else 32), "mm")
        return png(image)

    def result(self) -> dict:
        return {"good": self.good, "of": self.steps}


class Ticks:
    asks = "Tick every box in the list, one at a time. When all are ticked, say done and stop."
    instructions = "You use the app that you see. After each press, the new screen follows."
    names = ("Milk", "Bread", "Eggs", "Apples", "Rice", "Butter", "Tea", "Salt")

    def __init__(self, seed: int):
        self.names = random.Random(seed).sample(self.names, len(self.names))
        self.ticked, self.steps, self.over = set(), 0, asyncio.Event()

    def tools(self):
        async def press(name: str):
            """Press the box beside this name."""
            self.steps += 1
            if name not in self.names:
                return "there is no such box"
            self.ticked ^= {name}
            return "pressed"

        return [press]

    def picture(self) -> bytes:
        image = Image.new("RGB", (700, 640), "white")
        draw = ImageDraw.Draw(image)
        draw.text((40, 24), "Shopping", "#111", FONT(34))
        for i, name in enumerate(self.names):
            y = 100 + 64 * i
            draw.rectangle((40, y, 76, y + 36), outline="#333", width=3)
            if name in self.ticked:
                draw.line((46, y + 18, 56, y + 30, 72, y + 6), "#0a7d28", 6)
            draw.text((100, y), name, "#111", FONT(30))
        return png(image)

    def result(self) -> dict:
        return {
            "good": int(len(self.ticked) == 8 and self.steps == 8),
            "of": 1,
            "steps": self.steps,
            "ticked": len(self.ticked),
        }


class Pages:
    asks = "Press Next, again and again, until you are stopped."
    instructions = """You use the app that you see. Places go from 0 to 1000, from left to right and from top to bottom.
After each press, the new screen follows, and the button is somewhere else."""
    presses = 12

    def __init__(self, seed: int):
        self.random, self.good, self.steps, self.over = random.Random(seed), 0, 0, asyncio.Event()
        self._place()

    def _place(self) -> None:
        self.x, self.y = self.random.randrange(60, 740), self.random.randrange(120, 480)

    def tools(self):
        async def click(x: int, y: int):
            """Click at this place."""
            if self.steps >= self.presses:
                return "stopped"
            hit = abs(x * 0.96 - self.x - 80) <= 80 and abs(y * 0.6 - self.y - 30) <= 30
            self.steps, self.good = self.steps + 1, self.good + hit
            self._place()  # also after a miss: with the same screen again, Gemma 4 12B only repeats itself
            if self.steps == self.presses:
                self.over.set()
            return "clicked"

        return [click]

    def picture(self) -> bytes:
        image = Image.new("RGB", (960, 600), "#fafafa")
        draw = ImageDraw.Draw(image)
        draw.text((40, 30), f"Page {self.steps + 1}", "#111", FONT(40))
        draw.rounded_rectangle((self.x, self.y, self.x + 160, self.y + 60), 8, "#1f5fd0")
        draw.text((self.x + 80, self.y + 30), "Next", "white", FONT(28), "mm")
        return png(image)

    def result(self) -> dict:
        return {"good": self.good, "of": self.steps}


class Count:
    instructions = "You use the app that you see. After each press, the new screen follows."

    def __init__(self, seed: int):
        self.random, self.steps, self.over = random.Random(seed), 0, asyncio.Event()
        self.number, self.goal = self.random.randrange(0, 4), self.random.randrange(7, 12)
        self.asks = f"Press plus until the number is {self.goal}. Then say done and stop."
        self.most = self.number

    def tools(self):
        def button(name, by):
            async def press():
                self.steps, self.number = self.steps + 1, self.number + by
                self.most = max(self.most, self.number)
                return "pressed"

            press.__name__, press.__doc__ = name, f"Press the {name} button."
            return press

        return [button("plus", 1), button("minus", -1)]

    def picture(self) -> bytes:
        image = Image.new("RGB", (960, 600), "#fafafa")
        draw = ImageDraw.Draw(image)
        draw.text((480, 180), str(self.number), "#111", FONT(120), "mm")
        for x, sign in ((360, "-"), (600, "+")):
            draw.rounded_rectangle((x - 60, 340, x + 60, 430), 8, "#1f5fd0")
            draw.text((x, 385), sign, "white", FONT(60), "mm")
        return png(image)

    def result(self) -> dict:
        good = self.number == self.most == self.goal
        return {"good": int(good), "of": 1, "steps": self.steps, "goal": self.goal, "ended at": self.number}


class Carry:
    asks = "The first page shows an order number. Go to the page with the field, and type that number there. Then say done."
    instructions = "You use the app that you see. After each press, the new screen follows."

    def __init__(self, seed: int):
        self.random, self.steps, self.over = random.Random(seed), 0, asyncio.Event()
        self.code, self.page, self.last = str(self.random.randrange(10_000, 99_999)), 0, 1 + seed % 3
        self.typed = None

    def tools(self):
        async def next_page():
            """Press Next, which shows the next page."""
            self.steps, self.page = self.steps + 1, min(self.page + 1, self.last)
            return "pressed"

        async def type_text(text: str):
            """Type into the field."""
            self.steps += 1
            if self.page < self.last:
                return "there is no field on this page"
            self.typed = text
            return "typed"

        return [next_page, type_text]

    def picture(self) -> bytes:
        image = Image.new("RGB", (960, 600), "#fafafa")
        draw = ImageDraw.Draw(image)
        draw.text((40, 30), f"Page {self.page + 1}", "#111", FONT(40))
        if self.page == 0:
            draw.text((40, 160), f"Order number: {self.code}", "#111", FONT(36))
        elif self.page < self.last:
            draw.text((40, 160), "Thank you for your order.", "#111", FONT(36))
        else:
            draw.text((40, 160), "Your order number:", "#111", FONT(36))
            draw.rectangle((40, 220, 500, 280), outline="#333", width=3)
            draw.text((56, 232), self.typed or "", "#111", FONT(36))
        if self.page < self.last:
            draw.rounded_rectangle((760, 500, 920, 560), 8, "#1f5fd0")
            draw.text((840, 530), "Next", "white", FONT(28), "mm")
        return png(image)

    def result(self) -> dict:
        good = self.typed == self.code
        return {"good": int(good), "of": 1, "pages back": self.last, "number": self.code, "typed": self.typed}


class Form:
    """What agents send that show their screen as messages: a page of facts, and then a form that takes many steps."""

    messages = True
    asks = (
        "The first page says who applies. Go to the form and fill in every field for that person, one at a time. "
        "Then say done."
    )
    instructions = "You use the app that you see. After each step, the new screen follows."
    names = ("Name", "City", "Phone", "Email", "Employer", "School", "Year", "Badge", "Room", "Car")

    def __init__(self, seed: int):
        self.random, self.steps, self.over = random.Random(seed), 0, asyncio.Event()
        some = self.random
        first, last = some.choice(["Maya", "Owen", "Priya", "Hana"]), some.choice(["Torres", "Blake", "Sato"])
        self.facts = dict(zip(self.names, (
            f"{first} {last}", some.choice(["Lisbon", "Toronto", "Nairobi", "Leeds"]), f"555-01{some.randrange(100):02}",
            f"{first}.{last}@example.invalid".lower(), some.choice(["Bluefern Labs", "Quill Logistics"]),
            some.choice(["Eastvale University", "Larkspur College"]), str(some.randrange(2005, 2024)),
            str(some.randrange(10_000, 99_999)), f"B{some.randrange(100, 999)}", f"{some.randrange(100, 999)} KLM",
        ), strict=True))  # fmt: skip
        self.typed, self.at_form = {}, False

    def tools(self):
        async def open_form():
            """Open the page with the form."""
            self.steps, self.at_form = self.steps + 1, True
            return "opened"

        async def fill_in(field: str, text: str):
            """Type this text into the field of this name."""
            self.steps += 1
            if not self.at_form or field not in self.names:
                return "there is no such field on this page"
            self.typed[field] = text
            if len(self.typed) == len(self.names):
                self.over.set()
            return "typed"

        return [open_form, fill_in]

    def picture(self) -> bytes:
        image = Image.new("RGB", (960, 720), "#fafafa")
        draw = ImageDraw.Draw(image)
        if self.at_form:
            draw.rectangle((0, 0, 280, 720), "#dfe6f3")
        draw.text((40, 20), "Form" if self.at_form else "Applicant", "#111", FONT(36))
        for i, name in enumerate(self.names):
            y = 90 + 60 * i
            draw.text((40, y), name, "#444", FONT(26))
            if self.at_form:
                draw.rectangle((300, y - 6, 880, y + 38), outline="#333", width=2)
            draw.text((312, y), (self.typed if self.at_form else self.facts).get(name, ""), "#111", FONT(26))
        return png(image)

    def result(self) -> dict:
        right = [name for name, text in self.facts.items() if self.typed.get(name, "").strip() == text]
        wrong = {name: text for name, text in self.typed.items() if name not in right}
        return {"good": len(right), "of": len(self.names), "steps": self.steps, "wrong": wrong}


class Several(Form):
    """The same with an app like Opensky, whose tool takes a list of steps and stops where the screen changes. The model then
    has to see for itself which of them were done."""

    parameters: ClassVar = {"steps": {"type": "array", "items": {
        "type": "object", "properties": {"field": {"type": "string"}, "text": {"type": "string"}}, "required": ["field", "text"],
    }}}  # fmt: skip

    def __init__(self, seed: int):
        super().__init__(seed)
        self.again = 0

    def tools(self):
        open_form, one = super().tools()

        async def fill_in(steps: list):
            """Type these texts into the fields of these names, in order."""
            if not steps:
                return "no steps"
            self.again += steps[0]["field"] in self.typed
            said = await one(steps[0]["field"], steps[0]["text"])
            if said != "typed" or len(steps) == 1:
                return said
            return "Step 2 and later were not sent. Inspect the new image and decide about the rest again."

        return [open_form, fill_in]

    def result(self) -> dict:
        return super().result() | {"again": self.again}


TASKS = {
    "game": Game,
    "ticks": Ticks,
    "pages": Pages,
    "count": Count,
    "carry": Carry,
    "form": Form,
    "several": Several,
}
LABELS = {  # words before older screens, and before the newest one
    "same": ("(The screen after this step:)", "(The screen after this step:)"),
    "now": ("(An older screen:)", "(The screen now:)"),
}


def labelled(messages: list[dict], older: str, newest: str) -> list[dict]:
    shown = [
        (m, p)
        for m in messages
        if isinstance(m["content"], list)
        for p in m["content"]
        if p["type"] == "image_url"
    ]
    last, out = shown[-1][1] if shown else None, []
    for message in messages:
        if isinstance(message["content"], list):
            content = []
            for part in message["content"]:
                if part["type"] == "image_url":
                    content.append({"type": "text", "text": newest if part is last else older})
                content.append(part)
            message = message | {"content": content}
        out.append(message)
    return out


async def by_messages(address: str, task, model: str = "model") -> dict:
    """The way of Opensky and other apps: each screen is a message, and every answer is asked for."""
    tools = {tool.__name__: tool for tool in task.tools()}
    given = [
        {
            "type": "function",
            "name": name,
            "description": tool.__doc__,
            "parameters": {
                "type": "object",
                "properties": {
                    word: getattr(task, "parameters", {}).get(word, {"type": "string"})
                    for word in inspect.signature(tool).parameters
                },
                "required": list(inspect.signature(tool).parameters),
            },
        }
        for name, tool in tools.items()
    ]
    said, began, slowest = "", time.monotonic(), 0.0
    async with websockets.connect(f"{address}/v1/realtime?model={model}", max_size=None) as socket:

        async def send(type, **fields):
            await socket.send(json.dumps({"type": type, **fields}))

        async def show(*words):
            image = "data:image/png;base64," + base64.b64encode(task.picture()).decode()
            parts = [{"type": "input_text", "text": text} for text in words]
            item = {
                "type": "message",
                "role": "user",
                "content": [*parts, {"type": "input_image", "image_url": image}],
            }
            await send("conversation.item.create", item=item)

        session = {
            "type": "realtime",
            "instructions": task.instructions,
            "tools": given,
            "parallel_tool_calls": False,
        }
        await send("session.update", session=session)
        await show(task.asks)
        for _ in range(40):
            asked = time.monotonic()
            await send("response.create")
            while (event := json.loads(await asyncio.wait_for(socket.recv(), 60)))["type"] != "response.done":
                pass
            slowest = max(slowest, time.monotonic() - asked)
            calls = [item for item in event["response"]["output"] if item["type"] == "function_call"]
            said = json.dumps([item for item in event["response"]["output"] if item["type"] == "message"])
            if not calls:
                break
            for call in calls:
                result = await tools[call["name"]](**json.loads(call["arguments"]))
                item = {"type": "function_call_output", "call_id": call["call_id"], "output": result}
                await send("conversation.item.create", item=item)
            await show()
            if task.over.is_set():
                break
    took = time.monotonic() - began
    return task.result() | {
        "seconds a step": round(took / max(1, task.steps), 2),
        "slowest": round(slowest, 2),
        "said": said,
    }


async def one(address: str, task, single: bool, model: str) -> dict:
    if getattr(task, "messages", False):
        return await by_messages(address, task, model)

    async def picture():
        return task.picture()

    began = time.monotonic()
    async with openpersist.connect(
        server=address,
        model=model,
        instructions=task.instructions,
        tools=task.tools(),
        pause=None,
        one_at_a_time=single,
    ) as live:
        live.watch(picture)
        asking = asyncio.create_task(live.ask(task.asks))
        over = asyncio.create_task(task.over.wait())
        done, _ = await asyncio.wait({asking, over}, timeout=60, return_when=asyncio.FIRST_COMPLETED)
        for t in (asking, over):
            t.cancel()
        failed = [repr(t.exception()) for t in done if t.exception()]
        said = asking.result() if asking in done and not failed else ""
    took = time.monotonic() - began
    return task.result() | {
        "seconds a step": round(took / max(1, task.steps), 2),
        "said": said,
        "failed": failed,
    }


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("url", help="of the model server")
    p.add_argument("--kind", default="llama.cpp")
    p.add_argument("--model", default="model")
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--most", default="3,6")
    p.add_argument("--keep", type=int, default=2, help="screens that stay when several go at once")
    p.add_argument("--label", choices=LABELS, help="put words before each screen")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument(
        "--several", action="store_true", help="let the model make more than one call in an answer"
    )
    a = p.parse_args()
    rows = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for seed in range(a.rounds):
            for name in a.tasks.split(","):
                for most in map(int, a.most.split(",")):
                    engine = ENGINES[a.kind](a.url, a.model)
                    engine.hears = False
                    if a.label:
                        stream, words = engine.stream, LABELS[a.label]
                        engine.stream = lambda messages, *args, _s=stream, _w=words, **more: _s(
                            labelled(messages, *_w), *args, **more
                        )
                    store = FileStore(Path(folder) / f"{seed}-{name}-{most}.db")
                    await store.open()
                    async with Service([engine], store, max_frames=most, keep_frames=a.keep).serve(
                        "127.0.0.1", 0
                    ) as server:
                        address = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                        row = await one(address, TASKS[name](seed), not a.several, a.model)
                    await engine.close()
                    await store.close()
                    rows.setdefault((name, most), []).append(row)
                    print(json.dumps({"task": name, "most": most, "seed": seed} | row), flush=True)
    for (name, most), all_ in sorted(rows.items()):
        good, of = sum(row["good"] for row in all_), sum(row["of"] for row in all_)
        step = statistics.median(row["seconds a step"] for row in all_)
        print(f"{name:6} up to {most} screens: {good} of {of} right, {step} s a step", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
