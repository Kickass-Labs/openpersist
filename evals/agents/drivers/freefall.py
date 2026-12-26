"""Freefall's own OpenAI Realtime adapter, and those of StarDive and Anil-matcha's Open Skydive, which grew out of it.

Unchanged, they insist on https, so the stand has a certificate of its own, and that is the one trusted here.
"""

import asyncio
import importlib
import os
import sys
import tomllib
from pathlib import Path

import certifi

FILES = Path(os.environ["FILES"])
certifi.where = lambda: str(FILES / "certificate.pem")
sys.path.insert(0, f"{sys.argv[1]}/src")
[package] = Path(sys.argv[1]).glob("src/*/live/openai.py")
name = package.parents[1].name
agent = importlib.import_module(f"{name}.live.agent")
OpenAIRealtimeBackend = importlib.import_module(f"{name}.live.openai").OpenAIRealtimeBackend
Frame = importlib.import_module(f"{name}.types").Frame


async def main():
    [file] = Path(os.environ["SETTINGS"]).glob("*/config.toml")
    settings = tomllib.loads(file.read_text())
    model = settings["live_provider"].removeprefix("openai-realtime:")
    live = OpenAIRealtimeBackend(model, api_key="key", base_url=settings["base_urls"]["openai"])
    await live.connect(agent.LIVE_PROMPT, agent.TOOLS)
    picture, answered, said = (FILES / "frame.jpg").read_bytes(), asyncio.Event(), []

    async def listen():
        async for event in live.events():
            print(event.kind, event.text or event.name or "", event.args or "", flush=True)
            if event.kind == "tool_call":
                await live.send_tool_result(event.call_id, event.name, {"ok": True})
            if event.kind == "transcript_out":
                said.append(event.text)
            if event.kind == "turn_complete" and said:
                answered.set()

    listening = asyncio.create_task(listen())
    print("--- typed", flush=True)
    for seq in range(1, 5):  # it keeps two pictures and deletes the older ones
        await live.send_frame(Frame(picture, 1280, 800, 0.0, seq=seq))
    await live.send_text("Press the export button")
    await asyncio.wait_for(answered.wait(), 15)
    said.clear()
    answered.clear()
    print("--- spoken", flush=True)
    speech = (FILES / "speech24.pcm").read_bytes()
    for i in range(0, len(speech), 4800):
        await live.send_audio(speech[i : i + 4800], 24_000)
        await asyncio.sleep(0.04)
    await asyncio.wait_for(answered.wait(), 15)
    listening.cancel()
    await live.close()
    print("FINISHED")


asyncio.run(main())
