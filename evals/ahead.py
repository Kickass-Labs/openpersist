"""What does it bring that the model reads each new picture at once, and not only when an answer is wanted?

    python evals/ahead.py http://127.0.0.1:8106 --kind llama.cpp
    python evals/ahead.py http://127.0.0.1:8106 --kind llama.cpp --speech evals/speech/press.wav

Give it the address of a model server. It starts the service in front of that twice, with and without reading ahead,
and takes turns between them. The picture has one coloured button, and every new one has it somewhere else. It is
asked about at a moment that has nothing to do with when a picture comes:

- together:  one new picture, and the question right after it
- still:     one new picture, and the question 1 to 2 seconds later, as when someone reads a page and then asks
- 1, 0.2:    a new picture every so many seconds, as from a camera

In the first two the model calls a function to press the button. With a camera it only says the colour, because after a
press it would see the button somewhere else and press again. A spoken request always asks for a press.

`reading` is the part of the time in which the model server was busy with reading ahead. `unused` is the part of these
readings that no answer needed.
"""

import argparse
import asyncio
import json
import random
import statistics
import tempfile
import time
import wave
from contextlib import suppress
from pathlib import Path

from speed import COLOURS, picture

import openpersist
from openpersist.server import engine as engines
from openpersist.server.app import Service
from openpersist.server.metrics import metrics
from openpersist.server.store import FileStore

ABOUT = (
    "You look at a screen with one coloured button. When asked to press the button, call press with its colour, "
    "then say Done."
)
LOOK = "You look at a screen with one coloured button, and answer questions about it."


def watched(kind: type[engines.ModelServer]) -> type[engines.ModelServer]:
    """The same model server, but it notes how long it was reading ahead."""

    class Watched(kind):
        reads, busy = 0, 0.0

        async def read_ahead(self, *args, **options):
            started = time.perf_counter()
            self.reads += 1
            try:
                await super().read_ahead(*args, **options)
            finally:
                self.busy += time.perf_counter() - started

    return Watched


async def play(server: str, scene: str, rounds: int, clip: bytes, rate: int, pool: dict) -> list[dict]:
    pressed, rows = [], []

    async def press(colour: str) -> str:
        """Presses the button of this colour: red, green, blue or yellow."""
        pressed.append(colour)
        return "pressed"

    filmed = scene not in ("together", "still")
    # Without a function, or Qwen3.5-4B presses again and again when it is only asked for the colour.
    about, tools = (LOOK, []) if filmed and not clip else (ABOUT, [press])
    async with openpersist.connect(server=server, instructions=about, tools=tools, rate=rate) as live:
        events: asyncio.Queue = asyncio.Queue()
        now = {"colour": "red", "shown": "red"}

        async def read() -> None:
            async for event in live:
                events.put_nowait((time.perf_counter(), event))

        async def film(every: float) -> None:
            due = time.perf_counter()
            while True:
                await live.see(random.choice(pool[now["colour"]]))
                now["shown"] = now["colour"]
                due = max(due + every, time.perf_counter())
                await asyncio.sleep(due - time.perf_counter())

        tasks = [asyncio.create_task(read())]
        if filmed:
            tasks.append(asyncio.create_task(film(float(scene))))
        for _ in range(rounds):
            now["colour"], before = random.choice([c for c in COLOURS if c != now["colour"]]), len(pressed)
            if scene == "still":
                await live.see(random.choice(pool[now["colour"]]))
            await asyncio.sleep(random.uniform(1, 2))
            if scene == "together":
                await live.see(random.choice(pool[now["colour"]]))
            while not events.empty():
                events.get_nowait()
            asked, right = time.perf_counter(), now["shown"]
            if clip:
                sound = clip + bytes(rate * 2)  # a second of silence ends the turn
                step, asked = rate // 50 * 2, None
                began = time.perf_counter()
                for i, at in enumerate(range(0, len(sound), step)):
                    await asyncio.sleep(max(0, began + i * 0.02 - time.perf_counter()))
                    await live.hear(sound[at : at + step])
            else:
                await live.say("Which colour is the button? One word." if not tools else "Press the button.")
            begins = whole = None
            said = ""
            with suppress(TimeoutError):
                async with asyncio.timeout(30):
                    while True:
                        at, event = await events.get()
                        if event["type"] == "input_audio_buffer.speech_stopped":
                            asked = at
                        if asked is None:
                            continue
                        if (
                            event["type"] == "response.output_item.added"
                            and event["item"]["type"] == "function_call"
                        ) or (not tools and event["type"] == "response.output_text.delta"):
                            begins = begins or at - asked
                        if event["type"] == "response.done":
                            output = event["response"]["output"]
                            if any(item["type"] == "function_call" for item in output):
                                whole = whole or at - asked
                            elif output or event["response"]["status"] != "completed":
                                if not tools:
                                    whole = at - asked
                                    said = output[0]["content"][0]["text"].lower() if output else ""
                                break
            is_right = right in said if not tools else pressed[before:] == [now["colour"]]
            rows.append({"begins": begins, "whole": whole, "right": is_right})
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return rows


def outcomes() -> dict[str, float]:
    return {
        dict(labels)["outcome"]: value
        for (name, labels), value in metrics.values.items()
        if name == "openpersist_read_ahead_total"
    }


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("url", help="of the model server")
    p.add_argument("--kind", choices=["llama.cpp", "vllm"], default="llama.cpp")
    p.add_argument("--model", default="model", help="what the model server calls it")
    p.add_argument("--scenes", default="together,still,1,0.2")
    p.add_argument("--rounds", type=int, default=10, help="in one session")
    p.add_argument("--repeat", type=int, default=2, help="sessions for each scene, with and without")
    p.add_argument("--speech", help="a 16-bit mono WAV that asks for it, instead of typing")
    p.add_argument("--only", choices=["with", "without"])
    a = p.parse_args()
    rate, clip = 24_000, b""
    if a.speech:
        with wave.open(a.speech) as file:
            rate, clip = file.getframerate(), file.readframes(file.getnframes())
    pool = {colour: [picture(colour) for _ in range(12)] for colour in COLOURS}
    modes = [m for m in ("without", "with") if a.only in (None, m)]
    with tempfile.TemporaryDirectory() as folder:
        for scene in a.scenes.split(","):
            rows, about = {mode: [] for mode in modes}, {mode: [0, 0.0, 0.0, {}] for mode in modes}
            for n in range(a.repeat):
                for mode in modes if n % 2 == 0 else modes[::-1]:
                    engine = watched(engines.ENGINES[a.kind])(a.url, a.model)
                    engine.ahead, engine.hears, engine.silence = mode == "with", bool(clip), 120
                    store = FileStore(Path(folder) / f"{scene}-{mode}-{n}.db")
                    await store.open()
                    before, started = outcomes(), time.perf_counter()
                    async with Service([engine], store).serve("127.0.0.1", 0) as server:
                        address = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                        rows[mode] += await play(address, scene, a.rounds, clip, rate, pool)
                    await store.close()
                    await engine.close()
                    seen = about[mode]
                    seen[0] += engine.reads
                    seen[1] += engine.busy
                    seen[2] += time.perf_counter() - started
                    for name, value in outcomes().items():
                        seen[3][name] = seen[3].get(name, 0) + value - before.get(name, 0)
            for mode in modes:
                result = {"scene": scene, "ahead": mode}
                for what in ("begins", "whole"):
                    if got := sorted(row[what] for row in rows[mode] if row[what] is not None):
                        slow = got[min(len(got) - 1, int(0.95 * len(got)))]
                        result[what] = [round(v, 3) for v in (got[0], statistics.median(got), slow)]
                result["right"] = f"{sum(row['right'] for row in rows[mode])} of {len(rows[mode])}"
                reads, busy, took, answers = about[mode]
                if reads:
                    used = answers.get("ready", 0) + answers.get("waited", 0)
                    result |= {"reads": reads, "reading": round(busy / took, 2), "answers": answers}
                    result["unused"] = round(max(0, 1 - used / reads), 2)
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
