"""The planner of Freefall and of the agents that grew out of it: what they ask for every step of a typed request.

Their own settings are read by their own code, which also chooses and makes the planner.
"""

import asyncio
import importlib
import os
import sys
from pathlib import Path

FILES = Path(os.environ["FILES"])
os.environ["OPENAI_API_KEY"] = "key"
sys.path.insert(0, f"{sys.argv[1]}/src")
[package] = Path(sys.argv[1]).glob("src/*/live/openai.py")
name = package.parents[1].name
[settings] = Path(os.environ["SETTINGS"]).glob("*/config.toml")
load_config = importlib.import_module(f"{name}.config").load_config
get_provider = importlib.import_module(f"{name}.providers").get_provider
Message = importlib.import_module(f"{name}.providers.base").Message
Frame = importlib.import_module(f"{name}.types").Frame


async def main():
    config = load_config(settings)
    frame = Frame((FILES / "frame.jpg").read_bytes(), 1280, 800, 0.0, seq=1)
    messages = [Message("system", "You drive a computer."), Message("user", "Press the export button")]

    async def ask():
        planner = get_provider(config.provider, config)  # some make a new one for every request
        answer = "".join([piece async for piece in planner.stream(messages, images=[frame], max_tokens=800)])
        print(answer, planner.timing, flush=True)
        messages.extend((Message("assistant", answer), Message("user", "ok. The screen now:")))

    print("--- two steps of a request", flush=True)
    await ask()
    await ask()
    print("--- another request is stopped", flush=True)
    planner = get_provider(config.provider, config)
    answer = planner.stream(messages, images=[frame])
    async for piece in answer:
        print(piece, flush=True)
        break
    await answer.aclose()
    print("--- and one after that", flush=True)
    await ask()
    [chats] = importlib.import_module(f"{name}.providers.openpersist_chat")._chats.values()
    assert len(chats) == 1, "one connection is enough"
    print("FINISHED")


asyncio.run(main())
