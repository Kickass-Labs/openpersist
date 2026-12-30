"""How much time openpersist itself adds to one step of an agent.

    python evals/added.py                                   # every way, about a minute
    python evals/added.py --ways websocket --pictures line --steps 100

Needs no GPU. The model is a stand-in in a program of its own, which notes when the whole request had come and when the
last of its call went out. The service is a program of its own too, and saves its sessions to disk as always. A step has
two parts that are not the model's:

    there   from the moment the agent has its new picture until the model server has the whole request
    back    from the moment the model server sent the end of a call until the agent's function runs

`direct` is an agent that talks to the model server itself, without openpersist: a picture and a request at a time, with
the same earlier pictures. What openpersist adds is the difference to that.
"""

import argparse
import asyncio
import base64
import io
import json
import os
import random
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import httpx
from PIL import Image, ImageDraw, ImageFont

import openpersist

WORDS = [
    "open",
    "save",
    "export",
    "name",
    "total",
    "invoice",
    "from",
    "to",
    "date",
    "send",
    "reply",
    "search",
    "report",
    "north",
    "seven",
    "paid",
    "late",
]
TOKENS, EACH = 17, 0.005  # a call of Gemma 4 12B, a little faster than on an RTX 4080
READING = 0.03
SCREENS = 6  # pictures in a prompt, as the service keeps them


def painted(width: int, height: int, kind: str, change: int, page: int = 0) -> bytes:
    """A screen full of text. Another `change` has one other line, and another `page` is new all over."""
    rng = random.Random(page)
    image = Image.new("RGB", (width, height), "white")
    draw, font = ImageDraw.Draw(image), ImageFont.load_default(14 * width // 1280)
    draw.rectangle((0, 0, width // 6, height), tuple(rng.randrange(20, 120) for _ in range(3)))
    for i, y in enumerate(range(8, height, 24 * width // 1280)):
        words = random.Random(change) if i == 12 else rng
        draw.text((12, y), " ".join(rng.choices(WORDS, k=3)), "white", font)
        draw.text((width // 6 + 20, y), " ".join(words.choices(WORDS, k=22)), "black", font)
    file = io.BytesIO()
    image.save(file, kind, **({"quality": 80} if kind == "JPEG" else {"compress_level": 1}))
    return file.getvalue()


PICTURES = {
    "line": lambda i: painted(1280, 800, "JPEG", i),  # what `openpersist.screen` gives, with one other line
    "page": lambda i: painted(1280, 800, "JPEG", i, i),  # the same, and all of it is new
    "png": lambda i: painted(1280, 800, "PNG", i, i),
    "large": lambda i: painted(2560, 1600, "PNG", i, i),
}


async def stand_in(port: int) -> None:
    """A model server that calls `press` with the times at which it had the request and sent the end of the call."""

    async def answer(reader, writer):
        try:
            while True:
                head = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
                length = int(head.partition("content-length:")[2].split("\r\n")[0] or 0)
                body = await reader.readexactly(length)
                got = time.perf_counter()
                if "/chat/completions" not in head:
                    writer.write(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\n\r\n")
                    continue
                pictures = body.count(b"data:image/")
                writer.write(
                    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n"
                )

                def say(delta: dict, reason: str | None = None, writer=writer) -> None:
                    event = {"choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
                    line = f"data: {json.dumps(event)}\n\n".encode()
                    writer.write(f"{len(line):x}\r\n".encode() + line + b"\r\n")

                await asyncio.sleep(READING)
                call = {"index": 0, "id": f"c{got}", "function": {"name": "press", "arguments": ""}}
                say({"role": "assistant", "tool_calls": [call]})
                start = f'{{"got": {got}, "pictures": {pictures}, "note": "'
                for text in [start, *["word "] * (TOKENS - 2)]:
                    await asyncio.sleep(EACH)
                    say({"tool_calls": [{"index": 0, "function": {"arguments": text}}]})
                await asyncio.sleep(EACH)
                end = f'", "sent": {time.perf_counter()}}}'
                say({"tool_calls": [{"index": 0, "function": {"arguments": end}}]})
                say({}, "tool_calls")
                line = b"data: [DONE]\n\n"
                writer.write(f"{len(line):x}\r\n".encode() + line + b"\r\n0\r\n\r\n")
        except (asyncio.IncompleteReadError, ConnectionError):
            writer.close()

    server = await asyncio.start_server(answer, "127.0.0.1", port, limit=2**26)
    await server.serve_forever()


PARAMETERS = {
    "type": "object",
    "properties": {
        "got": {"type": "number"},
        "pictures": {"type": "integer"},
        "note": {"type": "string"},
        "sent": {"type": "number"},
    },
    "required": ["got", "pictures", "note", "sent"],
}


class Steps:
    """Notes the two parts of each step."""

    def __init__(self, pictures: list[bytes], steps: int):
        self.pictures, self.steps, self.done = pictures, steps, asyncio.Event()
        self.there, self.back, self.taken, self.n = [], [], 0.0, 0

    def take(self) -> bytes:
        self.n += 1
        self.taken = time.perf_counter()
        return self.pictures[self.n % len(self.pictures)]

    def ran(self, got: float, sent: float) -> None:
        now = time.perf_counter()
        self.there.append(got - self.taken)
        self.back.append(now - sent)
        if len(self.there) >= self.steps:
            self.done.set()

    def result(self) -> tuple[list[float], list[float]]:
        return self.there[SCREENS:], self.back[SCREENS:]  # the first ones have fewer pictures behind them


async def through(service: int, transport: str, steps: Steps) -> None:
    """An agent with openpersist, that looks after each of its functions."""

    async def press(got: float, pictures: int, note: str, sent: float) -> str:
        steps.ran(got, sent)
        return "ok"

    async def picture() -> bytes:
        return steps.take()

    tool = openpersist.Tool("press", press, "Presses a button.", PARAMETERS)
    async with openpersist.connect(
        "stand-in", server=f"ws://127.0.0.1:{service}", tools=[tool], transport=transport
    ) as live:
        assert live.transport == transport
        live.watch(picture, every=3600)
        await asyncio.sleep(1.5 if transport == "webrtc" else 0.2)
        await live.say("Go on pressing.")
        await steps.done.wait()


async def direct(model: int, steps: Steps) -> None:
    """The same agent without openpersist."""
    tools = [{"type": "function", "function": {"name": "press", "parameters": PARAMETERS}}]
    messages = [{"role": "user", "content": "Go on pressing."}]
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{model}", trust_env=False) as http:
        while not steps.done.is_set():
            kind = "png" if (picture := steps.take()).startswith(b"\x89PNG") else "jpeg"
            url = f"data:image/{kind};base64,{base64.b64encode(picture).decode()}"
            messages.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]})
            shown = [m for m in messages if isinstance(m["content"], list)]
            for message in shown[:-SCREENS]:
                message["content"] = "(An older frame of the screen.)"
            body = {"model": "stand-in", "messages": messages, "tools": tools, "stream": True}
            async with http.stream("POST", "/v1/chat/completions", json=body) as r:
                arguments = ""
                async for line in r.aiter_lines():
                    if not line.startswith("data: {"):
                        continue
                    for call in json.loads(line[6:])["choices"][0]["delta"].get("tool_calls") or ():
                        arguments += call["function"]["arguments"]
                        if arguments.endswith("}"):
                            given = json.loads(arguments)
                            steps.ran(given["got"], given["sent"])
            function = {"name": "press", "arguments": arguments}
            call = {"id": f"c{steps.n}", "type": "function", "function": function}
            messages += [
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call["id"], "content": "ok"},
            ]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(port: int, path: str = "/health") -> None:
    for _ in range(200):
        try:
            urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                f"http://127.0.0.1:{port}{path}", timeout=1
            )
            return
        except urllib.error.HTTPError:
            return
        except OSError:
            time.sleep(0.05)
    raise SystemExit("a program did not start")


def started(model: int, env: dict) -> list[subprocess.Popen]:
    return [
        subprocess.Popen([sys.executable, __file__, "--stand-in", str(model)]),
        subprocess.Popen([sys.executable, "-m", "openpersist.server.app"], env=env),
    ]


def ms(values: list[float]) -> str:
    ordered = sorted(values)
    return f"{statistics.median(values) * 1000:6.1f} ({ordered[int(len(ordered) * 0.95)] * 1000:.1f})"


async def measure(ways: list[str], kinds: list[str], count: int, engine: str, folder: str) -> None:
    model, service = free_port(), free_port()
    env = os.environ | {
        "MODEL": "stand-in",
        "ENGINE": engine,
        "ENGINE_URL": f"http://127.0.0.1:{model}",
        "PORT": str(service),
        "SESSIONS_FILE": str(Path(folder) / "sessions.db"),
    }
    programs = started(model, env)
    try:
        wait_for(model)
        wait_for(service)
        print("milliseconds, median (and slowest of 20)")
        print(f"{'picture':>16} {'way':>10} {'there':>16} {'back':>16} {'both':>16}   adds")
        for kind in kinds:
            pictures = [PICTURES[kind](i) for i in range(SCREENS + 2)]
            size, alone = f"{kind} {len(pictures[0]) // 1000} KB", None
            for way in ways:
                steps = Steps(pictures, count + SCREENS)
                work = direct(model, steps) if way == "direct" else through(service, way, steps)
                await asyncio.wait_for(work, 30 + count)
                there, back = steps.result()
                both = [a + b for a, b in zip(there, back, strict=True)]
                middle = statistics.median(both) * 1000
                alone = middle if way == "direct" else alone
                adds = "" if way == "direct" or alone is None else f"{middle - alone:6.1f}"
                print(
                    f"{size:>16} {way:>10} {ms(there):>16} {ms(back):>16} {ms(both):>16} {adds}", flush=True
                )
    finally:
        for program in programs:
            program.terminate()
            program.wait()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ways", nargs="+", default=["direct", "websocket", "webrtc"])
    p.add_argument("--pictures", nargs="+", default=["line", "page", "png"], choices=PICTURES)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--engine", default="vllm")
    p.add_argument("--stand-in", type=int, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.stand_in:
        return asyncio.run(stand_in(a.stand_in))
    with tempfile.TemporaryDirectory() as folder:
        asyncio.run(measure(a.ways, a.pictures, a.steps, a.engine, folder))


if __name__ == "__main__":
    main()
