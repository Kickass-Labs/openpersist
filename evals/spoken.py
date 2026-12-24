"""Do spoken requests end in the right function calls, and how soon?

    python evals/spoken.py ws://127.0.0.1:8080 --models gemma-4-12b --early 0,300

Says twelve requests in the computer's own voice (Windows, macOS, or espeak-ng or flite on Linux), as fast as a person
would, and compares the calls with what was asked. Two of them ask for nothing. The time is from the end of the speech
to the first call, so it is below zero for a call in the middle of a sentence. The voices are not real people, so this
compares ways to listen, and doesn't say how well one works in a real room.
"""

import argparse
import asyncio
import base64
import json
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
import wave
from array import array
from pathlib import Path
from urllib.parse import urlencode

from websockets.asyncio.client import connect

RATE = 16_000
CHUNK = RATE // 50 * 2  # 20 ms
INSTRUCTIONS = (
    "You are the user's hands on their computer and in their house. Do what they ask with your functions."
)


def tool(name: str, description: str, /, **properties) -> dict:
    parameters = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
    return {"type": "function", "name": name, "description": description, "parameters": parameters}


TOOLS = [
    tool("open_app", "Open an app on the computer", name={"type": "string"}),
    tool(
        "switch_light", "Turn the light in a room on or off", room={"type": "string"}, on={"type": "boolean"}
    ),
    tool("close_garage", "Close the garage door"),
    tool("open_garage", "Open the garage door"),
    tool("set_timer", "Start a timer", minutes={"type": "integer"}),
]


def light(room: str, on: bool) -> tuple:
    return "switch_light", {"room": room, "on": on}


def app(name: str) -> tuple:
    return "open_app", {"name": name}


REQUESTS = [
    (
        "Turn on the kitchen light, and close the garage door please, because I am going to bed now.",
        [light("kitchen", True), ("close_garage", {})],
    ),
    (
        "Open the calendar, and then set a timer for ten minutes so I don't miss the call.",
        [app("calendar"), ("set_timer", {"minutes": 10})],
    ),
    ("I was talking to my sister yesterday, and she told me about her trip to Portugal last summer.", []),
    (
        "Turn off the light in the bedroom, and tell me what you did when you are finished.",
        [light("bedroom", False)],
    ),
    ("Could you please go ahead and, um, open the, let me think, the calculator.", [app("calculator")]),
    (
        "Set a timer for fifteen minutes, because the pasta is already on the stove.",
        [("set_timer", {"minutes": 15})],
    ),
    (
        "Close the garage door, and also turn on the light in the hallway, it is getting dark outside.",
        [("close_garage", {}), light("hallway", True)],
    ),
    (
        "Open the music app and, once that is done, switch off the light in the living room.",
        [app("music"), light("living", False)],
    ),
    ("It was raining all day, so we stayed at home and watched an old movie together.", []),
    ("Do not open the garage, just turn on the light in the garage for me please.", [light("garage", True)]),
    ("Open the mail app, no wait, open the calendar instead.", [app("calendar")]),
    ("Please turn on the light in the office, I have to finish some work tonight.", [light("office", True)]),
]


def say(text: str, file: Path) -> None:
    match platform.system():
        case "Windows":
            script = (
                "Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.SetOutputToWaveFile('{file}'); $s.Speak($env:SAY); $s.Dispose()"
            )
            command = ["powershell", "-NoProfile", "-Command", script]
        case "Darwin":
            command = ["say", "-o", str(file), "--data-format=LEI16@16000", text]
        case _ if shutil.which("flite"):
            command = ["flite", "-voice", "slt", "-t", text, "-o", str(file)]
        case _:
            command = ["espeak-ng", "-v", "en-us", "-w", str(file), text]
    subprocess.run(command, check=True, env=os.environ | {"SAY": text})


def load(file: Path) -> bytes:
    """16-bit mono at our rate."""
    with wave.open(str(file)) as wav:
        rate, samples = (
            wav.getframerate(),
            array("h", wav.readframes(wav.getnframes()))[:: wav.getnchannels()],
        )
    last = len(samples) - 1
    count = len(samples) * RATE // rate
    loud = [abs(s) > 300 for s in samples]
    end = (len(loud) - loud[::-1].index(True)) * RATE // rate  # voices leave silence at the end
    return array("h", (samples[min(last, i * rate // RATE)] for i in range(min(count, end)))).tobytes()


def is_same(call: dict, wanted: tuple) -> bool:
    name, arguments = wanted
    got = json.loads(call["arguments"])
    return call["name"] == name and all(
        value in str(got.get(key)).lower() if isinstance(value, str) else got.get(key) == value
        for key, value in arguments.items()
    )


async def play(url: str, early: int, sound: bytes, wanted: list[tuple]) -> dict:
    key = os.environ.get("OPENPERSIST_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else None
    calls, heard = [], ""
    async with connect(url, max_size=None, additional_headers=headers) as socket:

        async def send(type, **fields):
            await socket.send(json.dumps({"type": type, **fields}))

        turns = {"type": "server_vad"} | ({"early_response_ms": early} if early else {})
        listening = {"format": {"type": "audio/pcm", "rate": RATE}, "turn_detection": turns}
        settings = {"instructions": INSTRUCTIONS, "tools": TOOLS, "audio": {"input": listening}}
        await socket.recv()
        await send("session.update", session=settings)
        while json.loads(await socket.recv())["type"] != "session.updated":
            pass
        began, seconds = time.monotonic(), len(sound) / 2 / RATE

        async def speak():
            pcm = sound + bytes(4 * RATE * 2)
            for i in range(0, len(pcm), CHUNK):
                await asyncio.sleep(max(0, began + (i + CHUNK) / 2 / RATE - time.monotonic()))
                await send("input_audio_buffer.append", audio=base64.b64encode(pcm[i : i + CHUNK]).decode())

        speaking = asyncio.create_task(speak())
        times = {}
        try:
            async with asyncio.timeout(seconds + 30):
                while "answer" not in times:
                    event = json.loads(await socket.recv())
                    now = time.monotonic() - began - seconds
                    match event["type"]:
                        case "conversation.item.input_audio_transcription.completed":
                            heard = f"{heard} {event['transcript']}".strip()
                            times["words"] = now
                        case "response.function_call_arguments.done":
                            times.setdefault("call", now)
                            calls.append(event)
                            result = {
                                "type": "function_call_output",
                                "call_id": event["call_id"],
                                "output": "done",
                            }
                            await send("conversation.item.create", item=result)
                        case "response.done":
                            response = event["response"]
                            if any(item["type"] == "function_call" for item in response["output"]):
                                await send("response.create")
                            elif response["status"] != "cancelled" and now > 0:
                                times["answer"] = now
        except TimeoutError:
            pass
        finally:
            speaking.cancel()
    left = list(calls)
    done = 0
    for want in wanted:
        if match := next((call for call in left if is_same(call, want)), None):
            left.remove(match)
            done += 1
    return times | {
        "heard": heard,
        "calls": [f"{c['name']} {c['arguments']}" for c in calls],
        "right": done == len(wanted) and not left,
        "missing": len(wanted) - done,
        "extra": len(left),
    }


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("server")
    p.add_argument(
        "--models", default="gemma-4-12b", help="names of models, or of ways to run one, to compare"
    )
    p.add_argument("--early", default="0,300", help="values of early_response_ms to compare; 0 is off")
    p.add_argument("--times", type=int, default=1)
    p.add_argument("--show", action="store_true", help="print every request")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        sounds = []
        for i, (text, _) in enumerate(REQUESTS):
            say(text, file := Path(folder) / f"{i}.wav")
            sounds.append(load(file))
    for model in a.models.split(","):
        for early in map(int, a.early.split(",")):
            url, rows = f"{a.server}/v1/realtime?{urlencode({'model': model})}", []
            for _ in range(a.times):
                for sound, (text, wanted) in zip(sounds, REQUESTS, strict=True):
                    rows.append(await play(url, early, sound, wanted))
                    if a.show:
                        print(json.dumps({"said": text} | rows[-1]), flush=True)
            result = {"model": model, "early_response_ms": early or None}
            result["right"] = f"{sum(row['right'] for row in rows)} of {len(rows)}"
            result |= {what: sum(row[what] for row in rows) for what in ("missing", "extra")}
            for what in ("words", "call", "answer"):
                if got := sorted(row[what] for row in rows if what in row):
                    result[what] = [round(t, 2) for t in (got[0], statistics.median(got), got[-1])]
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
