"""How fast is an answer when frames, speech and text come together, and for how many sessions at once?

    python evals/talking.py ws://127.0.0.1:8080 --model gemma-4-12b --sessions 1,2,4,8

Needs a model that hears, and MAX_SESSIONS at least as high as the largest number. Each
session gets a new 1280x736 screen every --every seconds together with a spoken request, and half of the time a
typed one. It should press Approve, or say the build status. Delay is from the end of the request, so it leaves
out the pause that a live microphone needs to notice that someone stopped talking.
"""

import argparse
import asyncio
import base64
import json
import os
import random
import re
import statistics
import time
import wave
from pathlib import Path
from urllib.parse import urlencode

from load import BUSY, HEIGHT, WIDTH, draw
from websockets.asyncio.client import connect

INSTRUCTIONS = "You see the user's screen live and hear the user. Press a button when they ask, or answer in a few words."
POINT = {"type": "integer", "minimum": 0, "maximum": 1000}
CLICK = {
    "type": "function",
    "name": "click",
    "description": "Press at a point in the window. x and y are 0-1000, relative to its width and height.",
    "parameters": {"type": "object", "properties": {"x": POINT, "y": POINT}, "required": ["x", "y"]},
}
RATE = 16_000
WORDS = {"press": "please click the button that says approve", "status": "what is the current status"}


def speech(name: str) -> str:
    with wave.open(str(Path(__file__).parent / "speech" / f"{name}.wav")) as file:
        assert (file.getframerate(), file.getnchannels(), file.getsampwidth()) == (RATE, 1, 2)
        return base64.b64encode(file.readframes(file.getnframes())).decode()


def make(name: str) -> dict:
    """One request and what a right answer to it is."""
    r = random.Random(name)
    image, button, status = draw(name)
    return {
        "image": image,
        "button": button,
        "status": status,
        "press": r.random() < 0.5,
        "typed": r.random() < 0.5,
    }


def is_right(turn: dict, output: list[dict]) -> bool:
    calls = [item for item in output if item["type"] == "function_call"]
    text = " ".join(item["content"][0]["text"] for item in output if item["type"] == "message").upper()
    if not turn["press"]:
        said = [word for word in (*BUSY, "READY") if word in text]
        return not calls and said == [turn["status"]] and (not turn["typed"] or "PLEASE" in text)
    if len(calls) != 1:
        return False
    at = json.loads(calls[0]["arguments"])
    x, y = at["x"] * WIDTH / 1000, at["y"] * HEIGHT / 1000
    left, top = turn["button"]
    return left <= x <= left + 260 and top <= y <= top + 130


async def play(a, turns: list[dict], start: float, sounds: dict[str, str]) -> list[dict]:
    key = os.environ.get("OPENPERSIST_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else None
    url = f"{a.server}/v1/realtime?{urlencode({'model': a.model})}"
    rows, i, written = [], 0, []
    async with connect(url, max_size=None, additional_headers=headers) as socket:

        async def send(type, **fields):
            await socket.send(json.dumps({"type": type, **fields}))

        async def until(type):
            """The event, and when the first part of an answer came on the way there."""
            first = None
            while True:
                event = json.loads(await socket.recv())
                if event["type"].startswith(("response.output_text", "response.function_call")):
                    first = first or time.monotonic()
                if event["type"] == "conversation.item.input_audio_transcription.completed":
                    written.append(" ".join(re.findall(r"[a-z]+", event["transcript"].lower())))
                if event["type"] == type:
                    return event, first
                if event["type"] == "error":
                    raise RuntimeError(event["error"]["message"])

        await socket.recv()
        listening = {"format": {"type": "audio/pcm", "rate": RATE}, "turn_detection": None}
        if a.no_transcripts:
            listening["transcription"] = None
        settings = {"instructions": INSTRUCTIONS, "tools": [CLICK], "audio": {"input": listening}}
        await send("session.update", session=settings)
        await until("session.updated")
        while i < len(turns):
            due = start + i * a.every
            await asyncio.sleep(max(0, due - time.monotonic()))
            turn = turns[i]
            await send("input_image_buffer.append", image=turn["image"])
            await asyncio.sleep(a.ahead)
            await send("input_audio_buffer.append", audio=sounds["press" if turn["press"] else "status"])
            await send("input_audio_buffer.commit")
            if turn["typed"]:
                text = "Do it now." if turn["press"] else "Say please at the end of your answer."
                item = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}
                await send("conversation.item.create", item=item)
            asked = time.monotonic()
            await send("response.create")
            done, first = await until("response.done")
            now = time.monotonic()
            if done["response"]["status"] != "completed":
                raise RuntimeError((await until("error"))[0])
            output = done["response"]["output"]
            rows.append(
                {
                    "due": i * a.every,
                    "first": (first or now) - asked,
                    "delay": now - asked,
                    "press": turn["press"],
                    "right": is_right(turn, output),
                }
            )
            if a.show:
                print(
                    json.dumps(
                        {**rows[-1], "status": turn["status"], "button": turn["button"], "output": output}
                    )
                )
            for item in output:
                if item["type"] == "function_call":
                    result = {"type": "function_call_output", "call_id": item["call_id"], "output": "ok"}
                    await send("conversation.item.create", item=result)
            i = max(i + 1, int((now - start) // a.every) + 1)
        if a.show:
            print(json.dumps({"written_down": written}))
        spoken = [WORDS["press" if row["press"] else "status"] for row in rows]
        for row, wanted, got in zip(
            rows, spoken, written, strict=False
        ):  # they come in order; the last may be missing
            row["heard"] = wanted == got
    return rows


async def measure(a, count: int, sounds: dict[str, str]) -> dict:
    needed = int((a.warmup + a.seconds) / a.every)
    run = random.randrange(10**6)
    turns = [[make(f"{run}-{s}-{i}") for i in range(needed)] for s in range(count)]
    start = time.monotonic() + 1
    rows = await asyncio.gather(
        *(play(a, turns[s], start + a.every * s / count, sounds) for s in range(count))
    )
    kept = [row for session in rows for row in session if row["due"] >= a.warmup]
    asked = count * sum(i * a.every >= a.warmup for i in range(needed))

    def share(rows) -> float | None:
        rows = list(rows)
        return round(sum(row["right"] for row in rows) / len(rows), 2) if rows else None

    def middle_and_p95(what) -> list[float]:
        values = sorted(row[what] for row in kept)
        return [round(statistics.median(values), 2), round(values[-(-95 * len(values) // 100) - 1], 2)]

    return {
        "sessions": count,
        "answers": len(kept),
        "answered_in_time": round(len(kept) / asked, 2),
        "first_part": middle_and_p95("first"),
        "whole_answer": middle_and_p95("delay"),
        "right_presses": share(row for row in kept if row["press"]),
        "right_transcripts": share({"right": row["heard"]} for row in kept if "heard" in row),
        "right_words": share(row for row in kept if not row["press"]),
    }


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("server")
    p.add_argument("--model", default="gemma-4-12b")
    p.add_argument("--sessions", default="1,2,4,8")
    p.add_argument("--every", type=float, default=2, help="seconds between requests in a session")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--warmup", type=float, default=15, help="seconds at the start that are not counted")
    p.add_argument(
        "--ahead",
        type=float,
        default=0,
        help="seconds the picture is there before the request, as on a live screen",
    )
    p.add_argument("--no-transcripts", action="store_true", help="leave out writing down what was said")
    p.add_argument("--show", action="store_true", help="print every answer")
    a = p.parse_args()
    sounds = {name: speech(name) for name in ("press", "status")}
    for count in map(int, a.sessions.split(",")):
        print(json.dumps(await measure(a, count, sounds)), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
