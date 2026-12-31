"""Talks to a model while it is answering and working, with and without `duplex`.

    python evals/joining.py --server ws://127.0.0.1:8080 --model gemma-4-12b
    python evals/joining.py --engine http://127.0.0.1:8081 --model gemma-4-12b     starts openpersist itself

Everything is typed, so that this is about the model and not about the ears. Five things are said, each at a random
moment of something longer:

    nod       "Mm-hm." while it explains something. It should go on where it was, and not begin again.
    change    "Make that Lisbon, not Rome." while it writes. The rest should be about Lisbon.
    question  "What is 17 plus 25?" while it presses eight buttons. It should answer, and press all eight.
    stop      "Stop, that is enough." while it presses them. It should press at most one more.
    skip      "Leave out button 6." while it presses them. It should press the others, and not that one.

It says how often each went right, and how long it took from what was said to the next word or call that knows of it.
"""

import argparse
import asyncio
import json
import os
import random
import re
import statistics
import tempfile
import time
from pathlib import Path

import openpersist
from openpersist.server.app import Service
from openpersist.server.models import load
from openpersist.server.store import FileStore

BRIEF = (
    "You are a helpful assistant in a live conversation. Speak in plain sentences, without lists or headings."
)
WORKER = (
    "You work for the user in a live session, and call press for each button, one at a time. "
    "Answer questions in one short sentence."
)
BUTTONS = 8
ANSWER = re.compile(r"\b(42|forty[- ]two)\b", re.IGNORECASE)
LISBON = re.compile(r"Lisbon|Alfama|Bel[eé]m|Baixa|Chiado|Bairro Alto|Tagus")  # not every answer names it


class Run:
    def __init__(self, live):
        self.live, self.events, self.said_at, self.first = live, [], None, None
        self.reader = asyncio.create_task(self.read())
        self.last = time.monotonic()

    async def read(self):
        joined = False
        async for event in self.live:
            now, kind = time.monotonic(), event["type"]
            self.last = now
            self.events.append((now, event))
            if self.said_at and (
                kind == "response.joined" or kind == "response.created" and now > self.said_at
            ):
                joined = True
            words = kind in ("response.output_text.delta", "response.function_call_arguments.delta")
            if joined and words and self.first is None:
                self.first = now - self.said_at

    def text(self, since=0.0):
        return "".join(
            e["delta"] for t, e in self.events if e["type"] == "response.output_text.delta" and t >= since
        )

    def joined(self):
        return any(e["type"] == "response.joined" for _, e in self.events)

    async def words(self, count):
        while len(self.text().split()) < count:
            await asyncio.sleep(0.01)

    async def say(self, text):
        self.said_at = time.monotonic()
        await self.live.say(text)

    async def quiet(self, seconds):
        """Waits until nothing has come for a while and no answer is open."""
        while True:
            begun = sum(e["type"] == "response.created" for _, e in self.events)
            done = sum(e["type"] == "response.done" for _, e in self.events)
            if begun == done and time.monotonic() - self.last > seconds:
                return self.reader.cancel()
            await asyncio.sleep(0.05)


def again(before, after):
    """Whether it began anew: five words in a row from what it had already said."""
    words = [re.findall(r"[a-z']+", text.lower()) for text in (before, after)]
    known = {tuple(words[0][i : i + 5]) for i in range(len(words[0]) - 4)}
    return any(tuple(words[1][i : i + 5]) in known for i in range(len(words[1]) - 4))


async def talk(connect, kind, dice, rest):
    async with connect(instructions=BRIEF) as live:
        run = Run(live)
        if kind == "nod":
            await live.say("Explain in about ten sentences how a bicycle stays upright.")
        else:
            await live.say("Tell me in about ten sentences what to see on a weekend in Rome.")
        await run.words(dice.randint(12, 60))
        before = run.text()
        at = time.monotonic()
        await run.say("Mm-hm." if kind == "nod" else "Make that Lisbon, not Rome.")
        await run.quiet(rest)
        after = run.text(at)
        if kind == "nod":
            good = len(after.split()) > 25 and not again(before, after)
        else:
            last = after[len(after) // 2 :]
            good = bool(LISBON.search(after)) and "Rome" not in last
        return good, run.first, {"joined": run.joined(), "before": before, "after": after}


async def work(connect, kind, dice, rest):
    pressed = []

    async def press(button: int):
        """Presses the button with this number"""
        await asyncio.sleep(0.3)
        pressed.append(button)
        return f"pressed button {button}"

    async with connect(instructions=WORKER, tools=[press]) as live:
        run = Run(live)
        await live.say(f"Press the buttons 1 to {BUTTONS}, in order.")
        when = dice.randint(1, 4)
        while len(pressed) < when:
            await asyncio.sleep(0.01)
        await asyncio.sleep(dice.random() * 0.4)
        said, before = (
            {
                "question": "What is 17 plus 25?",
                "stop": "Stop, that is enough.",
                "skip": "Leave out button 6.",
            }[kind],
            len(pressed),
        )
        await run.say(said)
        await run.quiet(rest)
        wanted = [b for b in range(1, BUTTONS + 1) if kind == "question" or b != 6]
        good = pressed == wanted and (kind == "skip" or bool(ANSWER.search(run.text())))
        if kind == "stop":
            good = len(pressed) <= before + 1
        return good, run.first, {"joined": run.joined(), "pressed": pressed, "text": run.text()}


async def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--server", default="", help="an openpersist server")
    parser.add_argument("--engine", default="", help="or a llama.cpp or vLLM server")
    parser.add_argument("--kind", default="llama.cpp")
    parser.add_argument("--model", default="test")
    parser.add_argument("--times", type=int, default=10)
    parser.add_argument("--rest", type=float, default=3.0, help="seconds of quiet that end a try")
    parser.add_argument("--only", default="")
    parser.add_argument("--duplex-only", action="store_true", help="leave out the tries without duplex")
    parser.add_argument("--out", default="")
    asked = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        store = FileStore(Path(folder) / "sessions.db")
        await store.open()
        if asked.engine:
            env = {name: value for name, value in os.environ.items() if name.startswith("ENGINE_")} | {
                "ENGINE": asked.kind,
                "ENGINE_URL": asked.engine,
                "MODEL": asked.model,
                "ENGINE_AHEAD": "1",
            }
            async with Service(load(env), store).serve("127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                await tries(asked, f"ws://127.0.0.1:{port}")
        else:
            await tries(asked, asked.server)
        await store.close()


async def tries(asked, server):
    results = []
    for kind, how in (("nod", talk), ("change", talk), ("question", work), ("skip", work), ("stop", work)):
        if asked.only and kind not in asked.only.split(","):
            continue
        for duplex in (True,) if asked.duplex_only else (True, False):

            def connect(duplex=duplex, **more):
                return openpersist.connect(asked.model, server=server, duplex=duplex, **more)

            dice, good, waits = random.Random(7), 0, []
            for i in range(asked.times):
                try:
                    async with asyncio.timeout(240):
                        right, wait, about = await how(connect, kind, dice, asked.rest)
                except TimeoutError:
                    right, wait, about = False, None, {"late": True}
                good += right
                waits += [wait] if wait else []
                results.append(
                    {"kind": kind, "duplex": duplex, "try": i, "right": right, "wait": wait, **about}
                )
            wait = f"{statistics.median(waits):.2f} s" if waits else "never"
            print(
                f"{kind:9} duplex {'on ' if duplex else 'off'} right {good} of {asked.times}, first word {wait}",
                flush=True,
            )
            if asked.out:
                Path(asked.out).write_text(
                    json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8"
                )


if __name__ == "__main__":
    asyncio.run(main())
