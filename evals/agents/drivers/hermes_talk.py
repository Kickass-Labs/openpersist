"""Hermes Talk, the voice plugin of Hermes Agent: its connection to a server of your own, from its own settings."""

import asyncio
import os
import sys
from pathlib import Path

FILES = Path(os.environ["FILES"])
os.environ |= {
    "TALK_PROVIDER": "local",
    "TALK_LOCAL_URL": f"{os.environ['OPENPERSIST_SERVER']}/v1/realtime",
    "TALK_LOCAL_MODEL": "test",
}
sys.path.insert(0, sys.argv[1])
import talk_config
import talk_realtime as rt
from talk_local_realtime import LocalRealtimeSession

PRESS = rt.ToolDefinition(
    "press", "Presses a button.", {"type": "object", "properties": {"button": {"type": "string"}}}
)


async def main():
    session = LocalRealtimeSession(auth_token="", auth_source="none", ws_url=talk_config.talk_local_url())
    setup = rt.SessionSetup(
        model=talk_config.talk_local_model(),
        voice=talk_config.talk_local_voice(),
        instructions="Press what you are asked to.",
        tools=(PRESS,),
    )
    await session.connect(setup)
    said = asyncio.Queue()

    async def listen():
        async for event in session:
            print(event, flush=True)
            if isinstance(event, rt.ProviderFailure):
                os._exit(1)
            if isinstance(event, rt.FunctionCall):
                await session.send([rt.SubmitToolResult(event.call_id, "pressed"), rt.StartResponse()])
            if isinstance(event, rt.Transcript) and event.role is rt.TranscriptRole.ASSISTANT and event.final:
                said.put_nowait(event.text)

    listening = asyncio.create_task(listen())
    print("--- typed", flush=True)
    await session.send([rt.AddInputText("typed_1", "Press the export button"), rt.StartResponse()])
    await asyncio.wait_for(said.get(), 15)
    print("--- spoken", flush=True)
    speech = (FILES / "speech24.pcm").read_bytes()
    for i in range(0, len(speech), 4800):
        await session.send([rt.AppendInputAudio(speech[i : i + 4800])])
        await asyncio.sleep(0.04)
    await asyncio.wait_for(said.get(), 15)
    listening.cancel()
    await session.close()
    print("FINISHED")


asyncio.run(main())
