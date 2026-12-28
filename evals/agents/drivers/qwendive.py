"""QwenDive's gateway: a step on a picture of the screen, what it checks afterwards, and an explanation."""

import asyncio
import base64
import os
import sys
from pathlib import Path

os.environ |= {
    "QWENDIVE_VLLM_URL": os.environ["OPENPERSIST_SERVER"].replace("ws", "http", 1) + "/v1",
    "QWENDIVE_VLLM_MODEL": "test",
    "QWENDIVE_API_KEY": "key",
    "QWENDIVE_API_STYLE": "openai",
}
sys.path.insert(0, sys.argv[1])
from server import gateway, openpersist

picture = base64.b64encode((Path(os.environ["FILES"]) / "frame.jpg").read_bytes()).decode()


async def main():
    window = {"screen_w": 1280, "screen_h": 800, "foreground_title": "Editor"}
    for history in ([], ["clicked Export"]):
        step, _, track = await gateway._plan_skydive_windows_batch(picture, "Press export", history, window)
        print("STEP", track, step, flush=True)
    assert step["done"] and step["speak"] == "Exported."
    print("INTENT", intent := await gateway._review_interruption("Stop that"), flush=True)
    print("CHECKED", checked := await gateway._verify_screen(picture, "keypad", "7"), flush=True)
    said = await gateway._generate_real_screen_explanation(picture, "What is this?", "Editor")
    print("EXPLAINED", said, flush=True)
    assert intent == "abort" and checked[0] and said == "A page with a blue button."
    assert sum(map(len, openpersist._sessions.values())) == 4, "one for each kind of question"
    print("FINISHED")


asyncio.run(main())
