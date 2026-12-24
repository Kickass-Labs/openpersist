"""The code in docs/start.md and the event loop of docs/python.md, run as they stand there."""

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
    openai_way, sdk_way = python_in("start.md")
    [events] = [code for code in python_in("python.md") if code.startswith("async for event")]
    door, key = entry
    engine = Talker([[SWITCH]], ["It is on."], ["Yes."])
    engine.model = "gemma-4-12b"
    async with serving(engine, store=store, app="", door=door) as url:
        env = os.environ | {
            "OPENPERSIST_SERVER": url.split("/v1/")[0],
            "OPENPERSIST_KEY": key or "none",
        }
        body = "print((await live.recv()).type)"
        lines = openai_way.replace("...", body).split("async with")
        openai_way = lines[0] + "async def main():\n    async with" + lines[1].replace("\n    ", "\n        ")
        openai_way = "import asyncio\n" + openai_way + "\nasyncio.run(main())\n"
        assert await run(openai_way, tmp_path, env) == ["session.created"]
        assert await run(sdk_way, tmp_path, env) == ["It is on.", "{'kitchen': True}"]
        asks = re.search(r" +print\(await live\.ask\(.*\n +print\(lights\)", sdk_way)[0]
        reading = "        await live.say('Is it on?')\n" + indent(events, "        ").replace(
            "print()", "return"
        )
        assert await run(sdk_way.replace(asks, reading), tmp_path, env) == ["Yes."]


def python_in(page: str) -> list[str]:
    return re.findall(r"```python\n(.*?)```", (DOCS / page).read_text(encoding="utf-8"), re.DOTALL)


async def run(code: str, folder: Path, env: dict) -> list[str]:
    file = folder / "first.py"
    file.write_text(code, encoding="utf-8")
    program = await asyncio.to_thread(  # not asyncio's own, which the loop of these tests lacks on Windows
        subprocess.run, [sys.executable, file], env=env, stdout=subprocess.PIPE, text=True, timeout=20
    )
    return program.stdout.splitlines()
