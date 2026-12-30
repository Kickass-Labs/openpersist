"""How many live sessions can one service carry? Opens them through the real service, all at once.

    python evals/load.py ws://127.0.0.1:8080 --sessions 1,2,4,6,8

Start the service with MAX_SESSIONS at least as high as the largest number. Each session is a 1280x736 screen with
a new frame every --every seconds. A session still busy when a frame is due skips to the newest one. Delay is
from the moment the frame was due until the decision arrived. The model should press Approve when the status is
READY and wait otherwise, which checks that answers stay sensible under load. It is not an accuracy test.
"""

import argparse
import asyncio
import base64
import io
import json
import os
import random
import statistics
import time
from urllib.parse import urlencode

from PIL import Image, ImageDraw, ImageFont
from websockets.asyncio.client import connect

WIDTH, HEIGHT = 1280, 736
PLACE = {"type": "integer", "minimum": 0, "maximum": 1000}
CLICK = {
    "type": "function",
    "name": "click",
    "description": "Press at a point on the screen. x is 0 at the left edge and 1000 at the right, y 0 at the top.",
    "parameters": {"type": "object", "properties": {"x": PLACE, "y": PLACE}, "required": ["x", "y"]},
}
GOAL = (
    "Whenever the build status is READY, press Approve. Otherwise call keep_watching. Never answer in words. "
    "This never ends."
)
BUSY = ("QUEUED", "BUILDING", "TESTING", "SCANNING")


def draw(name: str) -> tuple[str, tuple[int, int], str]:
    """A frame that no other session has, the corner of its button, and the status it shows."""
    r = random.Random(name)
    status = "READY" if r.random() < 0.2 else r.choice(BUSY)
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    d = ImageDraw.Draw(image)
    big, small = ImageFont.load_default(40), ImageFont.load_default(20)
    d.rectangle([0, 0, WIDTH, 80], fill="#1f3350")
    d.text((24, 18), "Deploy console", fill="white", font=big)
    d.text((60, 130), f"Build status: {status}", fill="black", font=big)
    for line in range(8):
        d.text((700, 130 + 32 * line), f"log {name}-{line}: {r.randrange(10**9)}", fill="#555555", font=small)
    x, y = r.choice([100, 500, 880]), r.choice([400, 500, 590])
    d.rectangle([x, y, x + 260, y + 130], outline="black", fill="#eeeeff")
    d.text((x + 50, y + 40), "Approve", fill="black", font=big)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode(), (x, y), status


def is_right(calls: list[dict], button: tuple[int, int] | None) -> bool:
    if button is None or not calls:
        return button is None and not calls
    at = json.loads(calls[0]["arguments"])
    x, y = at["x"] * WIDTH / 1000, at["y"] * HEIGHT / 1000
    return button[0] <= x <= button[0] + 260 and button[1] <= y <= button[1] + 130


async def play(a, frames, start: float, offset: float) -> list[dict]:
    rows, output, i = [], [], 0
    key = os.environ.get("OPENPERSIST_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else None
    url = f"{a.server}/v1/realtime?{urlencode({'model': a.model})}"
    async with connect(url, max_size=None, additional_headers=headers) as socket:

        async def send(type, **fields):
            await socket.send(json.dumps({"type": type, **fields}))

        await socket.recv()
        await send("session.update", session={"instructions": GOAL, "tools": [CLICK]})
        await socket.recv()
        while i < len(frames):
            due = start + offset + i * a.every
            await asyncio.sleep(max(0, due - time.monotonic()))
            image, corner, status = frames[i]
            button = corner if status == "READY" else None
            await send("input_image_buffer.append", image=image)
            if i == 0 or output:  # one that chose to wait is asked again by each new picture
                await send("response.create")
            while (event := json.loads(await socket.recv()))["type"] != "response.done":
                if event["type"] == "error":
                    raise RuntimeError(event["error"]["message"])
            now = time.monotonic()
            output = event["response"]["output"]
            calls = [item for item in output if item["type"] == "function_call"]
            rows.append({"due": due - start, "delay": now - due, "right": is_right(calls, button)})
            for call in calls:
                item = {"type": "function_call_output", "call_id": call["call_id"], "output": "ok"}
                await send("conversation.item.create", item=item)
            i = max(i + 1, int((now - start - offset) // a.every))
    return rows


async def measure(a, count: int) -> dict:
    needed = int((a.warmup + a.seconds) / a.every)
    run = random.randrange(10**6)  # new pictures each time, so that nothing is left in the cache
    frames = [[draw(f"{run}-{s}-{i}") for i in range(needed)] for s in range(count)]
    offsets = [random.Random(s).random() * a.every for s in range(count)]
    start = time.monotonic() + 1
    rows = await asyncio.gather(*(play(a, frames[s], start, offsets[s]) for s in range(count)))
    kept = [row for session in rows for row in session if row["due"] >= a.warmup]
    delays = sorted(row["delay"] for row in kept)
    expected = sum(o + i * a.every >= a.warmup for o in offsets for i in range(needed))
    return {
        "sessions": count,
        "every": a.every,
        "decisions": len(kept),
        "median": round(statistics.median(delays), 2),
        "p95": round(delays[-(-95 * len(delays) // 100) - 1], 2),
        "worst": round(delays[-1], 2),
        "frames_answered": round(len(kept) / expected, 2),
        "right": round(sum(row["right"] for row in kept) / len(kept), 2),
    }


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("server")
    p.add_argument("--model", default="qwen3.5-9b")
    p.add_argument("--sessions", default="1,2,4,6,8")
    p.add_argument("--every", type=float, default=2, help="seconds between frames")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--warmup", type=float, default=15, help="seconds at the start that are not counted")
    a = p.parse_args()
    for count in map(int, a.sessions.split(",")):
        print(json.dumps(await measure(a, count)), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
