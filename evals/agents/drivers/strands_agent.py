"""Strands Agents: its model for OpenAI Realtime, in a BidiAgent with one function."""

import asyncio
import os
from pathlib import Path

from strands import tool
from strands.bidi import BidiAgent
from strands.bidi.models.openai import realtime

FILES = Path(os.environ["FILES"])
realtime.OPENAI_REALTIME_URL = f"{os.environ['OPENPERSIST_SERVER']}/v1/realtime"  # it has no setting for it


@tool
def press(button: str) -> str:
    """Presses a button on the screen."""
    print("ACT", button, flush=True)
    return "pressed"


async def main():
    model = realtime.OpenAIRealtimeModel(model_id="test", transcription_model_id="whisper-1", api_key="key")
    agent = BidiAgent(model=model, tools=[press], system_prompt="Press what you are asked to.")
    await agent.start()
    said = asyncio.Queue()

    async def listen():
        async for event in agent.receive():
            print(event.get("type"), str(event)[:200], flush=True)
            if event.get("type") == "bidi_text_block":
                said.put_nowait(event)

    listening = asyncio.create_task(listen())
    print("--- typed", flush=True)
    await agent.send("Press the export button")
    await asyncio.wait_for(said.get(), 15)
    print("--- spoken", flush=True)
    speech = (FILES / "speech24.pcm").read_bytes()
    for i in range(0, len(speech), 4800):
        audio = {"format": "pcm", "source": {"bytes": speech[i : i + 4800]}}
        await agent.send({"audio_delta": audio})
        await asyncio.sleep(0.04)
    await asyncio.wait_for(said.get(), 15)
    listening.cancel()
    await agent.stop()
    print("FINISHED")


asyncio.run(main())
