"""OpenAI's Agents SDK for Python: a RealtimeAgent with one function."""

import asyncio
import base64
import os
from pathlib import Path

from agents import function_tool
from agents.realtime import RealtimeAgent, RealtimeRunner

FILES = Path(os.environ["FILES"])
ADDRESS = f"{os.environ['OPENPERSIST_SERVER']}/v1/realtime?model=test"


@function_tool
def press(button: str) -> str:
    """Presses a button on the screen."""
    print("ACT", button, flush=True)
    return "pressed"


async def main():
    agent = RealtimeAgent(name="Presser", instructions="Press what you are asked to.", tools=[press])
    runner = RealtimeRunner(agent, config={"model_settings": {"model_name": "test"}})
    async with await runner.run(model_config={"api_key": "key", "url": ADDRESS}) as session:
        ended = asyncio.Queue()

        async def listen():
            async for event in session:
                if event.type not in ("raw_model_event", "history_updated"):
                    print(event.type, getattr(event, "error", ""), flush=True)
                if event.type == "agent_end":
                    ended.put_nowait(event)

        listening = asyncio.create_task(listen())
        picture = base64.b64encode((FILES / "frame.jpg").read_bytes()).decode()
        print("--- typed", flush=True)
        await session.send_message(
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": f"data:image/jpeg;base64,{picture}"},
                    {"type": "input_text", "text": "Press the export button"},
                ],
            }
        )
        for _ in range(2):  # the call, and the answer after its result
            await asyncio.wait_for(ended.get(), 15)
        print("--- spoken", flush=True)
        speech = (FILES / "speech24.pcm").read_bytes()
        for i in range(0, len(speech), 4800):
            await session.send_audio(speech[i : i + 4800])
            await asyncio.sleep(0.04)
        for _ in range(2):
            await asyncio.wait_for(ended.get(), 15)
        listening.cancel()
    print("FINISHED")


asyncio.run(main())
