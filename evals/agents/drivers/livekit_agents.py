"""LiveKit Agents: its model for OpenAI Realtime, in an AgentSession without a room."""

import asyncio
import os
from pathlib import Path

from livekit import rtc
from livekit.agents import Agent, AgentSession, function_tool
from livekit.agents.voice.io import AudioInput
from livekit.plugins import openai

FILES = Path(os.environ["FILES"])


class Presser(Agent):
    def __init__(self):
        super().__init__(instructions="Press what you are asked to.")

    @function_tool
    async def press(self, button: str) -> str:
        """Presses a button on the screen."""
        print("ACT", button, flush=True)
        return "pressed"


class Microphone(AudioInput):
    def __init__(self):
        super().__init__(label="recording")
        self.sound = asyncio.Queue()

    async def __anext__(self) -> rtc.AudioFrame:
        return await self.sound.get()


async def main():
    model = openai.realtime.RealtimeModel(
        model="test",
        base_url=f"{os.environ['OPENPERSIST_SERVER'].replace('ws', 'http', 1)}/v1",
        api_key="key",
        modalities=["text"],
    )
    said, microphone = asyncio.Queue(), Microphone()
    async with AgentSession(llm=model) as session:
        session.input.audio = microphone

        @session.on("conversation_item_added")
        def added(event):
            print(
                event.item.type,
                getattr(event.item, "role", ""),
                getattr(event.item, "text_content", ""),
                flush=True,
            )
            if getattr(event.item, "role", "") == "assistant" and event.item.text_content:
                said.put_nowait(event.item.text_content)

        await session.start(Presser())
        print("--- typed", flush=True)
        session.generate_reply(user_input="Press the export button")
        await asyncio.wait_for(said.get(), 20)
        print("--- spoken", flush=True)
        speech = (FILES / "speech24.pcm").read_bytes()
        for i in range(0, len(speech), 4800):
            part = speech[i : i + 4800]
            microphone.sound.put_nowait(rtc.AudioFrame(part, 24_000, 1, len(part) // 2))
            await asyncio.sleep(0.04)
        await asyncio.wait_for(said.get(), 20)
    print("FINISHED", flush=True)


asyncio.run(main())
