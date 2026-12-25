"""LangChain's voice ReAct agent, with one function. It knows only the first version of OpenAI's format."""

import asyncio
import base64
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, f"{sys.argv[1]}/server/src")
from langchain_core.tools import tool
from langchain_openai_voice import OpenAIVoiceReactAgent

FILES = Path(os.environ["FILES"])


@tool
def press(button: str) -> str:
    """Presses a button on the screen."""
    print("ACT", button, flush=True)
    pressed.put_nowait(button)
    return "pressed"


pressed = asyncio.Queue()


async def person():
    print("--- typed", flush=True)
    content = [{"type": "input_text", "text": "Press the export button"}]
    item = {"type": "message", "role": "user", "content": content}
    yield json.dumps({"type": "conversation.item.create", "item": item})
    yield json.dumps({"type": "response.create"})
    await asyncio.wait_for(pressed.get(), 15)
    await asyncio.sleep(1)  # it tells nobody when a written answer has ended
    print("--- spoken", flush=True)
    speech = (FILES / "speech24.pcm").read_bytes()
    for i in range(0, len(speech), 4800):
        audio = base64.b64encode(speech[i : i + 4800]).decode()
        yield json.dumps({"type": "input_audio_buffer.append", "audio": audio})
        await asyncio.sleep(0.04)
    await asyncio.wait_for(pressed.get(), 15)
    await asyncio.sleep(1)
    print("FINISHED", flush=True)
    os._exit(0)


async def main():
    agent = OpenAIVoiceReactAgent(
        model="test",
        openai_api_key="key",
        url=f"{os.environ['OPENPERSIST_SERVER']}/v1/realtime",
        instructions="Press what you are asked to.",
        tools=[press],
    )

    async def heard(chunk):
        print(chunk, flush=True)

    await agent.aconnect(person(), heard)


asyncio.run(main())
