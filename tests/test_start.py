"""The programs in docs/start.md and docs/protocol.md, and the event loop of docs/python.md, run as they stand there."""

import asyncio
import os
import re
import subprocess
import sys
from pathlib import Path
from textwrap import indent

from service import serving
from test_conversation import Talker

DOCS = Path(__file__).parents[1] / "docs"
SWITCH = {"name": "switch_light", "arguments": '{"room": "kitchen", "on": true}'}


async def test_the_guide_works_as_written(store, entry, tmp_path):
    sdk_way, _ = python_in("start.md")
    [openai_way] = [code for code in python_in("protocol.md") if "asyncio.run" in code]
    [events] = [code for code in python_in("python.md") if code.startswith("async for event")]
    door, key = entry
    engine = Talker([[SWITCH]], ["It is on."], [[SWITCH]], ["It is on."], ["Yes."])
    engine.model = "gemma-4-12b"
    async with serving(engine, store=store, app="", door=door) as url:
        env = os.environ | {
            "OPENPERSIST_SERVER": url.split("/v1/")[0],
            "OPENPERSIST_KEY": key or "none",
        }
        assert await run(openai_way, tmp_path, env) == ["It is on.", "{'kitchen': True}"]
        assert await run(sdk_way, tmp_path, env) == ["It is on.", "{'kitchen': True}"]
        asks = re.search(r" +print\(await live\.ask\(.*\n +print\(lights\)", sdk_way)[0]
        reading = "        await live.say('Is it on?')\n" + indent(events, "        ").replace(
            "print()", "return"
        )
        assert await run(sdk_way.replace(asks, reading), tmp_path, env) == ["Yes."]


SOUND_SYSTEM = """
import threading

class PortAudioError(Exception): ...

class RawInputStream:
    def __init__(self, rate, blocksize, device, *, channels, dtype, callback):
        self.pieces = [b"\\0\\x40\\0\\xc0" * (blocksize // 2)] * 10 + [bytes(2 * blocksize)] * 30
        self.callback = callback

    def start(self):
        threading.Thread(target=lambda: [self.callback(piece, 0, None, None) for piece in self.pieces]).start()

    def close(self): ...
"""


async def test_the_program_that_sees_and_hears_works_as_written(store, entry, tmp_path):
    _, watching = python_in("start.md")
    (tmp_path / "sounddevice.py").write_text(SOUND_SYSTEM)
    door, key = entry
    note = {"name": "remember", "arguments": '{"note": "Milk"}'}
    engine = Talker([[note]], ["Written down."])
    engine.model, engine.hears = "gemma-4-12b", True
    async with serving(engine, store=store, app="", door=door) as url:
        env = os.environ | {"OPENPERSIST_SERVER": url.split("/v1/")[0], "OPENPERSIST_KEY": key or "none"}
        once = watching.replace('print(event["text"])', 'return print(event["text"])')
        said = await run(once.replace('"notes.txt"', repr(str(tmp_path / "notes.txt"))), tmp_path, env)
    assert said == ["Talk to it. Ctrl+C stops it.", "Written down."]
    assert (tmp_path / "notes.txt").read_text() == "Milk\n"


def test_the_readme_has_the_same_program():
    assert python_in("../README.md") == python_in("start.md")[1:]


def python_in(page: str) -> list[str]:
    return re.findall(r"```python\n(.*?)```", (DOCS / page).read_text(encoding="utf-8"), re.DOTALL)


async def run(code: str, folder: Path, env: dict) -> list[str]:
    file = folder / "first.py"
    file.write_text(code, encoding="utf-8")
    program = await asyncio.to_thread(  # not asyncio's own, which the loop of these tests lacks on Windows
        subprocess.run, [sys.executable, file], env=env, stdout=subprocess.PIPE, text=True, timeout=20
    )
    return program.stdout.splitlines()
