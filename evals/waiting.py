"""Whether the model speaks up when what someone asked for appears, and stays quiet until then.

    python evals/waiting.py http://127.0.0.1:8106 --kind llama.cpp

It gets the address of a model server that runs already, and starts the service itself. A screen shows one coloured
button, which changes every second. `without` leaves out what the service says to a model that looks again.

- tell:   "Tell me as soon as it is green"
- each:   the same each time, with green twice
- press:  it presses the button once that is green
- ask:    a plain question, which needs no waiting
- long:   "tell" with 12 seconds of the same colour first, in which it is asked again twice
- once:   a function that is called once for each time that it is green, with green twice
"""

import argparse
import asyncio
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

from speed import COLOURS, picture

import openpersist
from openpersist.server import engine as engines
from openpersist.server.app import Service
from openpersist.server.conversation import Conversation
from openpersist.server.store import FileStore

ABOUT = "You watch a screen with one coloured button."
SCENES = {
    "tell": "Tell me as soon as the button is green. Say nothing before that.",
    "each": "Tell me each time the button turns green, and stay silent in between.",
    "press": "Wait until the button is green, then press it once.",
    "long": "Tell me as soon as the button is green. Say nothing before that.",
    "once": "Watch the button.",
    "ask": "Which colour is the button? One word.",
}
OTHERS = [colour for colour in COLOURS if colour != "green"]


async def play(server: str, scene: str, every: float) -> tuple[str, list]:
    """How it went, and what the model said or did with the colour that was there."""
    now, done, answers = "", [], asyncio.Event()

    async def press() -> str:
        """Presses the button on the screen."""
        done.append((now, "press"))
        return "pressed"

    @openpersist.once
    async def green() -> str:
        """The button is green"""
        done.append((now, "green"))
        return "noted"

    tools = {"press": [press], "once": [green]}.get(scene, [])
    async with openpersist.connect(server=server, instructions=ABOUT, tools=tools) as live:

        async def read() -> None:
            async for event in live:
                if event["type"] == "response.done":
                    answers.set()
                if event["type"] == "response.output_text.done":
                    if scene not in ("press", "once"):  # there it may well say what it did
                        done.append((now, event["text"]))
                    if scene == "each":
                        await live.answer()  # go on watching

        reading = asyncio.create_task(read())
        colours = random.sample(OTHERS, 3) + ["green"]
        if scene in ("each", "once"):
            colours += random.sample(OTHERS, 2) + ["green"] + random.sample(OTHERS, 1)
        if scene == "long":
            colours = [colours[0], "green"]
        if scene == "ask":
            colours = random.sample([*COLOURS], 4)
        for i, now in enumerate(colours):
            await live.see(picture(now))
            if i == 0:
                await live.say(SCENES[scene])
                async with asyncio.timeout(60):  # the first answer is slow, because everything is new
                    await answers.wait()
            await asyncio.sleep(12 if scene == "long" and i == 0 else every)
        await asyncio.sleep(2)
        reading.cancel()
        await asyncio.gather(reading, return_exceptions=True)
    if scene == "ask":
        right = done and any(colour in done[0][1].lower() and colour == done[0][0] for colour in COLOURS)
        return ("right" if right else "wrong" if done else "no answer"), done
    if any(colour != "green" for colour, _ in done):
        return "too early or late", done
    wanted = colours.count("green")
    return ("right" if len(done) == wanted else "never" if not done else f"{len(done)} of {wanted}"), done


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("url", help="of the model server")
    p.add_argument("--kind", choices=["llama.cpp", "vllm"], default="llama.cpp")
    p.add_argument("--model", default="model", help="what the model server calls it")
    p.add_argument("--scenes", default=",".join(SCENES))
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--every", type=float, default=1, help="seconds between two pictures")
    p.add_argument("--only", choices=["with", "without"])
    a = p.parse_args()
    looks_again = Conversation._looks_again
    with tempfile.TemporaryDirectory() as folder:
        for scene in a.scenes.split(","):
            for mode in ("without", "with"):
                if a.only not in (None, mode):
                    continue
                Conversation._looks_again = looks_again if mode == "with" else lambda self: False
                random.seed(1)  # the same colours for both
                engine = engines.ENGINES[a.kind](a.url, a.model)
                engine.hears, engine.silence = False, 120
                store = FileStore(Path(folder) / f"{scene}-{mode}.db")
                await store.open()
                async with Service([engine], store).serve("127.0.0.1", 0) as server:
                    address = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                    rounds = [await play(address, scene, a.every) for _ in range(a.rounds)]
                await store.close()
                await engine.close()
                wrong = [done for how, done in rounds if how != "right"][:3]
                how = dict(Counter(how for how, _ in rounds))
                print(json.dumps({"scene": scene, "hint": mode, **how, "not right": wrong}), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
