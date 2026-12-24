"""How soon does a function call come after someone has asked for it, if they go on speaking?

    python evals/early.py ws://127.0.0.1:8080 --model gemma-4-12b
    python evals/early.py --stand-in

Plays "please click the button that says approve" and, right after it, "what is the current status", as fast as they were
spoken. It should press Approve, and can do so before the second part is over only if it is asked while someone speaks:
`early_response_ms`. Times are from the end of the first part. The stand-in is no model: it takes as long as you say, and
calls once the recording it is given has the whole first part. That measures the service without a GPU.
"""

import argparse
import asyncio
import base64
import io
import json
import os
import statistics
import tempfile
import time
import wave
from pathlib import Path
from urllib.parse import urlencode

from talking import RATE, speech
from websockets.asyncio.client import connect

from openpersist.server.app import Service
from openpersist.server.engine import ModelServer, Reply
from openpersist.server.store import FileStore

PRESS = {
    "type": "function",
    "name": "press",
    "description": "Press a button by its name",
    "parameters": {"type": "object", "properties": {"button": {"type": "string"}}, "required": ["button"]},
}
CHUNK = RATE // 50 * 2  # 20 ms


class StandIn(ModelServer):
    model, hears = "stand-in", True

    def __init__(self, enough: float, words: float, call: float):
        self.enough, self.words, self.call = enough, words, call
        self.asked = self.written = 0

    async def write_down(self, recordings, customer="", session=""):
        self.written += 1
        await asyncio.sleep(self.words)
        return Reply(f"{sum(map(_seconds, recordings)):.2f} seconds of words")

    async def stream(self, messages, tools, customer="", session="", **options):
        self.asked += 1
        await asyncio.sleep(self.call)
        users = [m["content"] for m in messages if m["role"] == "user"]
        heard = sum(_seconds(part) for turn in users for part in turn if part["type"] == "input_audio")
        if any(m["role"] == "tool" for m in messages):
            yield "It is pressed."
        elif heard >= self.enough:
            yield [{"name": "press", "arguments": '{"button": "Approve"}'}]
        else:
            yield [{"name": "keep_watching", "arguments": "{}"}]


def _seconds(recording: dict) -> float:
    with wave.open(io.BytesIO(base64.b64decode(recording["input_audio"]["data"]))) as file:
        return file.getnframes() / file.getframerate()


async def play(url: str, early: int | None, transcripts: bool, first: bytes, rest: bytes) -> dict:
    """The seconds from the end of the first part to the first call and to the last words."""
    key = os.environ.get("OPENPERSIST_KEY")
    async with connect(
        url, max_size=None, additional_headers={"Authorization": f"Bearer {key}"} if key else None
    ) as socket:

        async def send(type, **fields):
            await socket.send(json.dumps({"type": type, **fields}))

        turns = {"type": "server_vad"} | ({"early_response_ms": early} if early else {})
        listening = {"format": {"type": "audio/pcm", "rate": RATE}, "turn_detection": turns}
        if not transcripts:
            listening["transcription"] = None
        instructions = "Press buttons when the user asks for it, and answer in a few words."
        settings = {"instructions": instructions, "tools": [PRESS], "audio": {"input": listening}}
        await socket.recv()
        await send("session.update", session=settings)
        while json.loads(await socket.recv())["type"] != "session.updated":
            pass
        began = time.monotonic()
        times = {"over": len(rest) / 2 / RATE}

        async def speak():
            sound = first + rest + bytes(2 * RATE * 2)
            for i in range(0, len(sound), CHUNK):
                await asyncio.sleep(max(0, began + (i + CHUNK) / 2 / RATE - time.monotonic()))
                await send("input_audio_buffer.append", audio=base64.b64encode(sound[i : i + CHUNK]).decode())

        speaking = asyncio.create_task(speak())
        asked = began + len(first) / 2 / RATE
        calls = []
        async with asyncio.timeout(60):
            while "answer" not in times:
                event = json.loads(await socket.recv())
                now = time.monotonic() - asked
                if event["type"] == "response.function_call_arguments.done":
                    times.setdefault("call", now)
                    calls.append(event)
                    result = {
                        "type": "function_call_output",
                        "call_id": event["call_id"],
                        "output": "pressed",
                    }
                    await send("conversation.item.create", item=result)
                elif event["type"] == "response.done":
                    kinds = [item["type"] for item in event["response"]["output"]]
                    if "function_call" in kinds:
                        await send("response.create")
                    elif event["response"]["status"] == "completed":
                        times["answer"] = now
        speaking.cancel()
        times["right"] = [json.loads(c["arguments"])["button"].lower() for c in calls] == ["approve"]
    return times


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("server", nargs="?")
    p.add_argument("--model", default="gemma-4-12b")
    p.add_argument("--early", default="0,300", help="values of early_response_ms to compare; 0 is off")
    p.add_argument("--times", type=int, default=10)
    p.add_argument("--no-transcripts", action="store_true", help="go by the sound alone")
    p.add_argument("--stand-in", action="store_true", help="measure the service with no model")
    p.add_argument("--words", type=float, default=0.3, help="seconds the stand-in takes to write down speech")
    p.add_argument("--call", type=float, default=0.33, help="seconds the stand-in takes for an answer")
    a = p.parse_args()
    if not a.server and not a.stand_in:
        p.error("give the address of a server, or --stand-in")
    first, rest = (base64.b64decode(speech(name)) for name in ("press", "status"))
    for early in map(int, a.early.split(",")):
        engine, rows = StandIn(len(first) / 2 / RATE, a.words, a.call), []
        for _ in range(a.times):
            if a.stand_in:
                with tempfile.TemporaryDirectory() as folder:
                    store = FileStore(Path(folder) / "sessions.db")
                    await store.open()
                    async with Service([engine], store).serve("127.0.0.1", 0) as server:
                        address = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/realtime"
                        rows.append(await play(address, early, not a.no_transcripts, first, rest))
                    await store.close()
            else:
                url = f"{a.server}/v1/realtime?{urlencode({'model': a.model})}"
                rows.append(await play(url, early, not a.no_transcripts, first, rest))
        result = {"early_response_ms": early or None, "speech_over": round(rows[0]["over"], 2)}
        for what in ("call", "answer"):
            if got := [row[what] for row in rows if what in row]:
                result[what] = [round(f(got), 2) for f in (min, statistics.median, max)]
        result["right"] = f"{sum(row['right'] for row in rows)} of {len(rows)}"
        if a.stand_in:
            result["asked"], result["written_down"] = engine.asked / a.times, engine.written / a.times
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
