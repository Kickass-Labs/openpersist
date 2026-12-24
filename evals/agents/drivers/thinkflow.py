"""The live client of ThinkFlowLab's openSkydive. It takes speech only."""

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, f"{sys.argv[1]}/bridge")
from openskydive_bridge.live_openai_realtime import OpenAIRealtime
from openskydive_bridge.live_port import INTENT_TOOL

FILES = Path(os.environ["FILES"])


async def main():
    live = OpenAIRealtime({"OPENAI_API_KEY": "key"}, f"{os.environ['ADDRESS']}/realtime?model=test")
    done = asyncio.Event()

    async def on(event):
        print(event.kind, event.text or event.name or event.reason, flush=True)
        if event.kind == "call":
            await live.respond(event.call_id, event.name, "started")
        if event.kind == "said" and "Done" in event.text:
            done.set()

    live.bind_task_state(lambda: False)
    await live.open("You listen.", [INTENT_TOOL], on)
    await live.speech_start()
    speech = (FILES / "speech16.pcm").read_bytes()
    for i in range(0, len(speech), 3200):
        await live.audio(speech[i : i + 3200])
        await asyncio.sleep(0.02)
    await live.frame((FILES / "frame.jpg").read_bytes())
    await live.speech_end()
    await asyncio.wait_for(done.wait(), 15)
    await live.close()
    print("FINISHED")


asyncio.run(main())
