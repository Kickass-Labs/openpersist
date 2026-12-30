"""How well does the picture get through on a poor line, over a WebSocket and over WebRTC?

    python evals/lines.py                              # every line, both ways; about 3 minutes
    python evals/lines.py --lines mobile --ways webrtc
    python evals/lines.py --python                     # the Python client instead of a web page

Needs no GPU. A web page in Chromium shows a made-up screen full of text. The model is a stand-in that asks for the next
screen again and again. For every step this measures how long it takes from the moment the function is done until the
model is asked with the new screen, and how much that picture still looks like the real one.

The lines are made up too. Lost packets cost a WebSocket one trip there and back each, which is kinder than real TCP.
"""

import argparse
import asyncio
import base64
import io
import math
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageStat
from playwright.async_api import async_playwright

import openpersist
from openpersist.server import rtc
from openpersist.server.app import Service
from openpersist.server.engine import ModelServer
from openpersist.server.store import FileStore

ROOT = Path(__file__).parent.parent
# Upload in bits per second, seconds one way, and the share of packets lost.
LINES = {
    "good": (50e6, 0.01, 0.0),
    "home": (5e6, 0.02, 0.0),
    "mobile": (2e6, 0.04, 0.01),
    "poor": (1e6, 0.05, 0.03),
}
PACKET = 1200
QUEUE = 0.4  # seconds of waiting packets that the line holds before it drops new ones
THINKS = 0.8

PAGE = """<!doctype html><canvas id="screen" width="1280" height="720"></canvas><script type="module">
import { connect } from "/openpersist.js";
const context = document.getElementById("screen").getContext("2d");
const words = "open save export name total invoice from to date send reply search report north seven paid late".split(" ");
const some = (n) => Array.from({ length: n }, () => words[Math.floor(Math.random() * words.length)]).join(" ");
function paint() {
  context.fillStyle = "#fff"; context.fillRect(0, 0, 1280, 720);
  context.fillStyle = `hsl(${Math.random() * 360} 60% 35%)`; context.fillRect(0, 0, 220, 720);
  context.font = "14px sans-serif"; context.fillStyle = "#fff";
  for (let y = 40; y < 700; y += 34) context.fillText(some(3), 20, y);
  context.fillStyle = "#222";
  for (let y = 40; y < 700; y += 24) context.fillText(some(16), 250, y);
}
paint();
function type() {
  context.fillStyle = "#fff"; context.fillRect(240, 340, 1040, 24);
  context.fillStyle = "#222"; context.font = "14px sans-serif"; context.fillText(some(16), 250, 356);
}
const change = { page: paint, line: type }[new URLSearchParams(location.search).get("change")];
const run = async () => { change(); await truth(document.getElementById("screen").toDataURL("image/png")); return "ok"; };
window.go = async (server, transport) => {
  const live = await connect({ server, transport, model: "test", tools: [{ name: "next", run }] });
  live.watch(document.getElementById("screen"));
  await new Promise((resolve) => setTimeout(resolve, 1500));
  await live.ask("Go on");
  return live.transport;
};
</script>"""


WORDS = PAGE.split('words = "')[1].split('"')[0].split()


class Screen:
    """The same for Python, as a JPEG each time that it is looked at."""

    def __init__(self, change: str):
        self.change, self.font = {"page": self.paint, "line": self.type}[change], ImageFont.load_default(14)
        self.paint()

    def paint(self) -> None:
        self.image = Image.new("RGB", (1280, 720), "white")
        self.pen = ImageDraw.Draw(self.image)
        shade = tuple(random.randrange(40, 140) for _ in range(3))
        self.pen.rectangle((0, 0, 220, 720), shade)
        for y in range(28, 690, 34):
            self.pen.text((20, y), self.some(3), "white", self.font)
        for y in range(28, 690, 24):
            self.pen.text((250, y), self.some(16), "#222", self.font)

    def type(self) -> None:
        self.pen.rectangle((240, 340, 1280, 363), "white")
        self.pen.text((250, 344), self.some(16), "#222", self.font)

    def some(self, n: int) -> str:
        return " ".join(random.choices(WORDS, k=n))

    def saved(self, kind: str) -> bytes:
        self.image.save(file := io.BytesIO(), kind, **({"quality": 80} if kind == "JPEG" else {}))
        return file.getvalue()


async def python_app(server: str, way: str, change: str, real: list) -> str:
    screen = Screen(change)

    def next() -> str:
        screen.change()
        real.append((time.monotonic(), "," + base64.b64encode(screen.saved("PNG")).decode()))
        return "ok"

    async with openpersist.connect("test", server=server, tools=[next], transport=way) as live:
        live.watch(lambda: screen.saved("JPEG"))
        await asyncio.sleep(1.5)
        await live.ask("Go on")
        return live.transport


class Asker(ModelServer):
    """Asks for the next screen so many times, and remembers when it was asked and what it saw."""

    model, silence = "test", 60

    def __init__(self, steps: int):
        self.steps, self.asked = steps, []

    async def stream(
        self, messages, tools, customer="", session="", must_call=False, max_tokens=None, one_call=False, **_
    ):
        pictures = [p for m in messages if isinstance(m["content"], list) for p in m["content"]]
        pictures = [p["image_url"]["url"] for p in pictures if p["type"] == "image_url"]
        self.asked.append((time.monotonic(), pictures[-1] if pictures else None))
        await asyncio.sleep(THINKS)
        if len(self.asked) > self.steps:
            yield "Done."
            return
        yield [{"name": "next", "arguments": "{}"}]


class Line:
    """The way up from the page to the service. What comes down only takes its time."""

    def __init__(self, bits: float, delay: float, loss: float):
        self.bits, self.delay, self.loss = bits, delay, loss
        self.free_at, self.sent = 0.0, 0

    def leaves(self, size: int) -> float:
        """When a packet that is ready now has left."""
        self.free_at = max(self.free_at, time.monotonic()) + size * 8 / self.bits
        self.sent += size
        return self.free_at

    async def tcp(self, port: int) -> int:
        async def up(reader, writer):
            held, on_its_way = 0.0, asyncio.Queue()

            async def arrive():
                while piece := await on_its_way.get():
                    await asyncio.sleep(piece[0] - time.monotonic())
                    writer.write(piece[1])
                writer.close()

            arriving = asyncio.create_task(arrive())
            while data := await reader.read(PACKET):
                there = self.leaves(len(data)) + self.delay
                if random.random() < self.loss:  # sent again, while all that follows waits
                    there += 2 * self.delay
                held = max(held, there)
                on_its_way.put_nowait((held, data))
                await asyncio.sleep(max(0, self.free_at - time.monotonic() - 0.02))
            on_its_way.put_nowait(None)
            await arriving

        async def down(reader, writer):
            while data := await reader.read(65536):
                await asyncio.sleep(self.delay)
                writer.write(data)

        async def pair(reader, writer):
            there, back = await asyncio.open_connection("127.0.0.1", port)
            await asyncio.gather(up(reader, back), down(there, writer), return_exceptions=True)

        server = await asyncio.start_server(pair, "127.0.0.1", 0, limit=4 * PACKET)
        return server.sockets[0].getsockname()[1]

    async def udp(self, host: str, port: int) -> int:
        """Stands between the page and the port that a call listens on."""
        loop, line = asyncio.get_running_loop(), self
        page = None

        class Front(asyncio.DatagramProtocol):
            def datagram_received(self, data, address):
                nonlocal page
                page = address
                if line.free_at - time.monotonic() > QUEUE:
                    return
                there = line.leaves(len(data)) + line.delay
                if random.random() >= line.loss:
                    loop.call_at(there, back.sendto, data)

        class Back(asyncio.DatagramProtocol):
            def datagram_received(self, data, _):
                if random.random() >= line.loss:
                    loop.call_later(line.delay, front.sendto, data, page)

        front, _ = await loop.create_datagram_endpoint(Front, (host, 0))
        back, _ = await loop.create_datagram_endpoint(Back, remote_addr=(host, port))
        return front.get_extra_info("sockname")[1]


async def serve_page() -> str:
    script = (ROOT / "web" / "openpersist.js").read_text()

    async def answer(reader, writer):
        path = (await reader.readuntil(b"\r\n\r\n")).split()[1].partition(b"?")[0]
        kind, body = ("text/javascript", script) if path == b"/openpersist.js" else ("text/html", PAGE)
        head = f"HTTP/1.1 200 OK\r\nContent-Type: {kind}; charset=utf-8\r\nConnection: close\r\n\r\n"
        writer.write((head + body).encode())
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(answer, "127.0.0.1", 0)
    return f"http://localhost:{server.sockets[0].getsockname()[1]}"


def likeness(shown: str, real: str) -> float:
    """The peak signal-to-noise ratio in decibels. Small text is easy to read from
    about 25 on. Around 15 it is another screen, so the model was shown an old one."""
    a, b = (Image.open(io.BytesIO(base64.b64decode(p.partition(",")[2]))).convert("L") for p in (shown, real))
    if a.size != b.size:
        a = a.resize(b.size)
    error = ImageStat.Stat(ImageChops.difference(a, b)).rms[0]
    return 99.0 if error == 0 else 20 * math.log10(255 / error)


async def measure(name: str, way: str, change: str, steps: int, keep: Path | None, python: bool) -> None:
    line, engine, real = Line(*LINES[name]), Asker(steps), []
    answer = rtc.Call.answer

    async def through_the_line(self, offer, address="", host=""):
        hidden = "".join(x for x in offer.splitlines(keepends=True) if not x.startswith("a=candidate:"))
        lines = (await answer(self, hidden, address)).split("\r\n")  # so there is no way around the line
        found = next(x for x in lines if x.startswith("a=candidate:")).split()
        host, port = found[4], found[5]
        front = await line.udp(host, int(port))
        return "\r\n".join(
            x.replace(f"{host} {port} ", f"{host} {front} ")
            for x in lines
            if not x.startswith("a=candidate:")
            or f" {host} {port} " in x  # a computer may have more addresses
        )

    rtc.Call.answer = through_the_line
    site = await serve_page()
    with tempfile.TemporaryDirectory() as folder:
        store = FileStore(Path(folder) / "sessions.db")
        await store.open()
        async with (
            Service([engine], store, origins=[site]).serve("127.0.0.1", 0) as server,
            async_playwright() as p,
        ):
            port = await line.tcp(server.sockets[0].getsockname()[1])
            address = f"ws://127.0.0.1:{port}"
            if python:
                used = await python_app(address, way, change, real)
            else:
                browser = await p.chromium.launch()
                page = await browser.new_page()
                await page.expose_function("truth", lambda picture: real.append((time.monotonic(), picture)))
                await page.goto(f"{site}?change={change}")
                await page.wait_for_function("() => !!window.go")
                used = await page.evaluate("([s, t]) => go(s, t)", [address, way])
                await browser.close()
        await store.close()
    asked = engine.asked[1:]
    waits = [then - done for (then, _), (done, _) in zip(asked, real, strict=True)]
    alike = [likeness(shown, picture) for (_, shown), (_, picture) in zip(asked, real, strict=True)]
    if keep:
        (keep / f"{name}-{way}.jpg").write_bytes(base64.b64decode(asked[-1][1].partition(",")[2]))
    print(
        f"{name:7} {way:10} {used if used != way else '':10} until the model is asked: median "
        f"{statistics.median(waits):.2f} s, slowest {max(waits):.2f} s; picture: median "
        f"{statistics.median(alike):.0f} dB, worst {min(alike):.0f} dB; sent {line.sent / steps / 1000:.0f} KB a step",
        flush=True,
    )


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--lines", nargs="+", choices=LINES, default=list(LINES))
    p.add_argument("--ways", nargs="+", default=["websocket", "webrtc"])
    p.add_argument(
        "--change", choices=["page", "line"], default="page", help="how much of the screen is new each time"
    )
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--keep", type=Path, help="a folder for the last picture that the model got in each case")
    p.add_argument("--python", action="store_true", help="the Python client instead of a web page")
    a = p.parse_args()
    for name in a.lines:
        for way in a.ways:
            command = [
                __file__,
                "--lines",
                name,
                "--ways",
                way,
                "--change",
                a.change,
                "--steps",
                str(a.steps),
            ]
            if len(a.lines) * len(a.ways) == 1:
                return await measure(name, way, a.change, a.steps, a.keep, a.python)
            command += ["--keep", str(a.keep)] if a.keep else []
            command += ["--python"] * a.python
            await (await asyncio.create_subprocess_exec(sys.executable, *command)).wait()


if __name__ == "__main__":
    asyncio.run(main())
