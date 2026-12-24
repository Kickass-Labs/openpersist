"""MiniSkydive's live client, with nothing but its settings changed."""

import asyncio
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, f"{sys.argv[1]}/src")
from skydive_agent.config import LLMConfig
from skydive_agent.llm.realtime_bridge import RealtimeSessionBridge
from skydive_agent.types import ScreenFrame

FILES = Path(os.environ["FILES"])
PICTURE = (FILES / "frame.jpg").read_bytes()
SETTINGS = LLMConfig(
    dialect="openai_realtime",
    base_url=os.environ["ADDRESS"].removesuffix("/v1"),
    model="test",
    api_key_value="key",
)


def frame(seq=1):
    return ScreenFrame(PICTURE, 1280, 800, seq)


async def fresh(seq):
    return frame(seq)


async def act(command, _):
    print("ACT", command.verb, command.args, flush=True)
    return SimpleNamespace(ok=True)


async def emit(kind, **more):
    print(kind, str(more)[:200], flush=True)


async def main():
    completed = asyncio.Event()

    async def close(status, _):
        print("CLOSED", status, flush=True)
        if status == "completed":
            completed.set()

    async def ignore(*_):
        pass

    live = RealtimeSessionBridge(
        cfg_getter=lambda: SETTINGS,
        coord_space_getter=lambda: "pixel",
        max_steps_getter=lambda: 8,
        latest_frame_getter=frame,
        fresh_frame_capturer=fresh,
        action_executor=act,
        event_emitter=emit,
        label_setter=ignore,
        on_task_open=ignore,
        on_task_close=close,
        pcm24_to_16k=lambda pcm: pcm,
    )
    print("--- typed", flush=True)
    await live.submit_text("Press the export button")
    await asyncio.wait_for(completed.wait(), 15)
    completed.clear()
    print("--- spoken", flush=True)
    speech = (FILES / "speech24.pcm").read_bytes()
    for i in range(0, len(speech), 4800):
        await live.push_audio_24k(speech[i : i + 4800])
        await asyncio.sleep(0.04)
    await asyncio.wait_for(completed.wait(), 15)
    await live.aclose()
    print("FINISHED")


asyncio.run(main())
