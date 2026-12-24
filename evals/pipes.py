"""Do the pipes hold, whatever model is behind them? A long session through our real service with everything around it
going wrong: a bad network, crashes, and a model server that goes away.

    python evals/pipes.py --minutes 10
    python evals/pipes.py --minutes 10 --web     # the app is a web page in Chromium, with web/openpersist.js
    python evals/pipes.py --minutes 10 --webrtc  # over WebRTC; also with --web, where pictures stay JPEG

Needs no GPU. The model is a stand-in that calls `count` with the next number and always knows what it should have been
sent, so nothing here depends on how clever a model is.

It fails if a call is lost, doubled or out of order, if something the user said does not reach the model exactly once,
or if the session does not go on after a fault.
"""

import argparse
import asyncio
import base64
import io
import itertools
import json
import os
import random
import re
import statistics
import sys
import tempfile
import time
import wave
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from PIL import Image

import openpersist
from openpersist.client import rtc

THINKS = 0.15  # seconds until the stand-in starts to answer
BITS = 40
FRAME = os.urandom(75_000)  # about what a screen takes as a JPEG
with wave.open(str(Path(__file__).parent / "speech" / "status.wav")) as file:
    CLIP = file.readframes(file.getnframes()) + bytes(32_000)  # someone speaks, and a pause


class Model:
    """Speaks the HTTP of vLLM and of other servers with OpenAI's format, and remembers what it was shown."""

    def __init__(self):
        self.mode, self.reached, self.answered = "ok", {}, {}
        self.ages, self.seen, self.problems, self.last = [], set(), [], ""
        self.recordings, self.deaf = 0, False

    async def serve(self) -> int:
        self.server = await asyncio.start_server(self._connection, "127.0.0.1", 0, limit=2**26)
        return self.server.sockets[0].getsockname()[1]

    async def _connection(self, reader, writer) -> None:
        with suppress(ConnectionError, asyncio.IncompleteReadError):
            while head := await reader.readuntil(b"\r\n\r\n"):
                size = int(re.search(rb"content-length: (\d+)", head.lower())[1])
                body = await reader.readexactly(size)
                if (body := await self.look(head, body, writer)) is None:
                    continue
                if b"/audio/transcriptions" in head.split(b"\r\n")[0]:
                    await self._write_down(body, writer)
                else:
                    await self._answer(json.loads(body), writer)
        writer.close()

    async def look(self, head: bytes, body: bytes, writer) -> bytes | None:
        """For a model server that can do more: the body to go on with, or None if this was answered here."""
        return body

    async def _write_down(self, body: bytes, writer) -> None:
        if self.mode == "away":
            writer.write(b"HTTP/1.1 503 Away\r\ncontent-length: 0\r\n\r\n")
            return
        if b"RIFF" not in body:
            self.problems.append("a recording arrived without its sound")
        self.recordings += 1
        await asyncio.sleep(THINKS)
        text = json.dumps({"text": "some words"}).encode()
        writer.write(b"HTTP/1.1 200 OK\r\ncontent-length: %d\r\n\r\n%s" % (len(text), text))

    async def _answer(self, body: dict, writer) -> None:
        arrived = time.perf_counter()
        if self.mode == "away":
            writer.write(b"HTTP/1.1 503 Away\r\ncontent-length: 0\r\n\r\n")
            return
        if self.mode == "too busy":
            writer.write(b"HTTP/1.1 429 Slow down\r\ncontent-length: 0\r\n\r\n")
            return
        if self.mode == "only comments":
            writer.write(b"HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n")
            while True:
                writer.write(_chunk(": PROCESSING\n\n"))
                await writer.drain()
                await asyncio.sleep(0.5)
        if self.mode == "hangs":
            await asyncio.sleep(3600)
        if not body.get("stream"):
            text = json.dumps({"choices": [{"message": {"content": "some words"}}]}).encode()
            writer.write(b"HTTP/1.1 200 OK\r\ncontent-length: %d\r\n\r\n%s" % (len(text), text))
            return
        done = self._look(body["messages"], arrived)
        await asyncio.sleep(THINKS)
        writer.write(b"HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n")
        call = {"index": 0, "function": {"name": "count", "arguments": json.dumps({"number": done + 1})}}
        if self.mode == "breaks off":
            self.mode = "ok"
            event = json.dumps({"choices": [{"delta": {"tool_calls": [call]}}]})
            writer.write(_chunk(f"data: {event}\n\n"))
            await writer.drain()
            raise ConnectionError
        if self.mode == "ends early":  # and closes the connection properly
            self.mode = "ok"
            event = json.dumps({"choices": [{"delta": {"tool_calls": [call]}}]})
            writer.write(_chunk(f"data: {event}\n\n") + b"0\r\n\r\n")
            return
        self.answered[done + 1] = time.perf_counter()
        event = json.dumps({"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]})
        writer.write(_chunk(f"data: {event}\n\ndata: [DONE]\n\n") + b"0\r\n\r\n")

    def _look(self, messages: list[dict], arrived: float) -> int:
        done, texts, frame = 0, [], None
        for message in messages:
            if message["role"] == "tool" and message["content"].isdigit():
                done = max(done, int(message["content"]))
            if message["role"] == "user":
                for part in message["content"]:
                    if part["type"] == "input_audio" and self.deaf:
                        self.problems.append("a model that does not hear was sent sound")
                    if part["type"] == "text":
                        texts += re.findall(r"say (\d+)\.", part["text"])
                    elif part["type"] == "image_url":
                        frame = part["image_url"]["url"]
        said = [int(text) for text in texts]
        if said != sorted(set(said)):
            self.problems.append(f"shown twice or out of order: {said}")
        self.seen |= set(said)
        if frame and frame != self.last:
            self.last = frame
            data = base64.b64decode(frame.split(",")[1])
            taken = float(data[2:22]) if data.endswith(FRAME) else read_clock(data)
            self.ages.append((arrived, arrived - taken))
        self.reached.setdefault(done, arrived)
        return done


def clock() -> bytes:
    """A picture that says when it was taken, and still does after it was video: a square is black or white."""
    picture = Image.frombytes("RGB", (80, 60), FRAME[: 80 * 60 * 3]).resize((640, 480))
    for bit in range(BITS):
        shade = 255 * (int(time.perf_counter() * 1000) >> bit & 1)
        picture.paste((shade,) * 3, (bit % 8 * 80, bit // 8 * 80, bit % 8 * 80 + 80, bit // 8 * 80 + 80))
    picture.save(file := io.BytesIO(), "JPEG")
    return file.getvalue()


def read_clock(data: bytes) -> float:
    picture = Image.open(io.BytesIO(data)).convert("L")
    places = [(bit % 8 * 80 + 40, bit // 8 * 80 + 40) for bit in range(BITS)]
    return sum((picture.getpixel(place) > 127) << bit for bit, place in enumerate(places)) / 1000


def _chunk(text: str) -> bytes:
    return b"%x\r\n%s\r\n" % (len(text), text.encode())


class Network:
    """Between the app and the service."""

    def __init__(self, port: int, delay: float, bandwidth: float):
        self.port, self.delay, self.bandwidth = port, delay, bandwidth
        self.flows, self.calls, self.open = set(), [], asyncio.Event()
        self.open.set()

    async def serve(self) -> int:
        self.server = await asyncio.start_server(self._connection, "127.0.0.1", 0)
        return self.server.sockets[0].getsockname()[1]

    async def _connection(self, reader, writer) -> None:
        try:
            to = await asyncio.open_connection("127.0.0.1", self.port)
        except OSError:
            return writer.close()
        both = writer, to[1]
        self.flows.add(both)
        with suppress(OSError):
            await asyncio.wait(
                [
                    asyncio.create_task(self._pass(reader, to[1], self.bandwidth)),
                    asyncio.create_task(self._pass(to[0], writer, 0)),
                ],
                return_when=asyncio.FIRST_COMPLETED,
            )
        self.flows.discard(both)
        for end in both:
            end.close()

    async def _pass(self, reader, writer, bandwidth: float) -> None:
        line: asyncio.Queue = asyncio.Queue(maxsize=64)

        async def arrive() -> None:
            while (item := await line.get()) is not None:
                due, data = item
                await asyncio.sleep(max(0, due - time.perf_counter()))
                await self.open.wait()
                writer.write(data)
                await writer.drain()

        arriving = asyncio.create_task(arrive())
        try:
            with suppress(OSError):
                while data := await reader.read(16_384):
                    if bandwidth:
                        await asyncio.sleep(len(data) / bandwidth)
                    await line.put((time.perf_counter() + self.delay, data))
                await line.put(None)
                await arriving
        finally:
            arriving.cancel()

    async def udp(self, host: str, port: int) -> int:
        """The same for WebRTC, between the page and the port of one call. A cut one stays silent for good."""
        loop, network, page = asyncio.get_running_loop(), self, []
        broken = asyncio.Event()
        self.calls.append(broken)

        class Way(asyncio.DatagramProtocol):
            def __init__(self, to_page: bool):
                self.to_page = to_page

            def datagram_received(self, data, address):
                if not self.to_page:
                    page[:] = [address]
                if network.open.is_set() and not broken.is_set():
                    end, to = (front, page[0]) if self.to_page else (back, None)
                    loop.call_later(network.delay, lambda: end.is_closing() or end.sendto(data, to))

        front, _ = await loop.create_datagram_endpoint(lambda: Way(False), (host, 0))
        back, _ = await loop.create_datagram_endpoint(lambda: Way(True), remote_addr=(host, port))
        return front.get_extra_info("sockname")[1]

    def cut(self) -> None:
        for call in self.calls:
            call.set()
        for flow in list(self.flows):
            for end in flow:
                end.transport.abort()


class Service:
    def __init__(self, module: str, env: dict, log: str):
        self.module, self.env, self.log = module, os.environ | env, open(log, "ab")  # noqa: SIM115

    async def start(self) -> None:
        self.process = await asyncio.create_subprocess_exec(
            *(sys.executable, "-m", self.module), env=self.env, stderr=self.log
        )

    async def crash(self) -> None:
        with suppress(ProcessLookupError):
            self.process.kill()
        await self.process.wait()

    def memory(self) -> float:
        """In MB. Only on Linux."""
        with suppress(OSError):
            status = Path(f"/proc/{self.process.pid}/status").read_text()
            return int(re.search(r"VmRSS:\s+(\d+)", status)[1]) / 1000
        return 0


PAGE = """async ([server, offset, frame, clip, transport]) => {
    const { fetch } = window; // so that a call goes through our bad network too
    window.fetch = async (...asked) => {
        const answer = await fetch(...asked);
        const text = await answer.text();
        const [, host, port] = text.match(/a=candidate:\\S+ 1 udp \\d+ (\\S+) (\\d+)/) ?? [];
        const other = port && (await udp(host, Number(port)));
        const lines = text.split("\\r\\n"); // without the computer's other addresses, which would lead around it
        const kept = lines.filter((line) => !line.startsWith("a=candidate:") || line.includes(` ${host} ${port} `));
        const changed = kept.join("\\r\\n").replaceAll(`${host} ${port} `, `${host} ${other} `);
        return new Response(changed, { status: answer.status });
    };
    const { connect } = await import("/openpersist.js");
    const bytes = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
    const parameters = { type: "object", properties: { number: { type: "integer" } }, required: ["number"] };
    const run = ({ number }) => counted(number);
    window.live = await connect({ server, transport, model: "stand-in", tools: [{ name: "count", parameters, run }] });
    live.on("closed", ({ error }) => ended(error.message));
    live.watch(() => {
        const taken = (Date.now() / 1000 + offset).toFixed(6).padStart(20, "0");
        return `data:image/jpeg;base64,${btoa("\xff\xd8" + taken + "  ")}${frame}`;
    });
    const context = new AudioContext();
    const microphone = context.createMediaStreamDestination();
    const samples = new Int16Array(bytes(clip).buffer);
    const buffer = context.createBuffer(1, samples.length, 16000);
    buffer.copyToChannel(Float32Array.from(samples, (s) => s / 32768), 0);
    window.speak = () => {
        const source = new AudioBufferSourceNode(context, { buffer });
        source.connect(microphone);
        source.start();
    };
    await live.listen(microphone.stream);
    if (live.transport !== transport) throw new Error("it uses another transport");
}"""


class WebPage:
    """The same app as a page in Chromium, as far as this file needs it."""

    def __init__(self, count: Callable[[int], Awaitable[int]], transport: str):
        self._count, self._transport, self._failure = count, transport, None
        self.udp = None  # the way through the network for a call

    async def serve(self) -> str:
        """The page's origin."""

        async def answer(reader, writer):
            with suppress(ConnectionError, asyncio.IncompleteReadError):
                script = (await reader.readuntil(b"\r\n\r\n")).startswith(b"GET /openpersist.js")
                file = Path(__file__).parents[1] / "web" / "openpersist.js"
                kind, body = ("javascript", file.read_bytes()) if script else ("html", b"<!doctype html>")
                writer.write(
                    b"HTTP/1.1 200 OK\r\nconnection: close\r\ncontent-type: text/%s\r\ncontent-length: %d\r\n\r\n%s"
                    % (kind.encode(), len(body), body)
                )
                await writer.drain()
            writer.close()

        self._server = await asyncio.start_server(answer, "127.0.0.1", 0)
        self._origin = f"http://localhost:{self._server.sockets[0].getsockname()[1]}"
        return self._origin

    @asynccontextmanager
    async def open(self, address: str):
        from playwright.async_api import async_playwright  # only this part needs it

        def ended(why: str) -> None:
            self._failure = why

        async with async_playwright() as p:
            browser = await p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
            self._page = await browser.new_page()
            await self._page.expose_function("counted", self._count)
            await self._page.expose_function("ended", ended)
            await self._page.expose_function("udp", self.udp)
            await self._page.goto(self._origin)
            offset = time.perf_counter() - time.time()
            frame, clip = (base64.b64encode(data).decode() for data in (FRAME, CLIP))
            await self._page.evaluate(PAGE, [address, offset, frame, clip, self._transport])
            yield self
            print("connected at the end over", await self._page.evaluate("live.transport"))
            await browser.close()

    async def answer(self) -> None:
        await self._page.evaluate("live.answer()")

    async def say(self, text: str, answer: bool = True) -> None:
        await self._page.evaluate("([text, answer]) => live.say(text, { answer })", [text, answer])

    async def speak(self) -> None:
        await self._page.evaluate("speak()")
        await asyncio.sleep(len(CLIP) / 32_000)


@asynccontextmanager
async def python_app(address: str, count: Callable, picture: Callable, transport: str, udp: Callable):
    class Through(rtc.Line):
        """Its calls go through our bad network too."""

        async def _offer(self) -> str:
            lines = (await super()._offer()).splitlines(keepends=True)
            return "".join(x for x in lines if not x.startswith("a=candidate:"))  # no way around it

        async def _set_answer(self, sdp: str) -> None:
            _, _, _, _, host, port, *_ = next(
                x for x in sdp.splitlines() if x.startswith("a=candidate:")
            ).split()
            other = await udp(host, int(port))
            lines = sdp.splitlines(keepends=True)
            kept = [x for x in lines if not x.startswith("a=candidate:") or f" {host} {port} " in x]
            await super()._set_answer("".join(kept).replace(f"{host} {port} ", f"{host} {other} "))

    rtc.Line = Through
    async with openpersist.connect(
        "stand-in", server=address, tools=[count], rate=16_000, transport=transport
    ) as live:

        async def speak() -> None:
            for i in range(0, len(CLIP), 3200):
                await live.hear(CLIP[i : i + 3200])
                await asyncio.sleep(0.1)

        live.speak = speak
        live.watch(picture, every=0.5)
        yield live
        print("connected at the end over", live.transport)


def options() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--minutes", type=float, default=5)
    p.add_argument("--every", type=float, default=15, help="seconds between two faults; 0 for none")
    p.add_argument("--delay", type=float, default=0.03, help="seconds that the network takes, each way")
    p.add_argument("--bandwidth", type=float, default=1.25, help="MB per second from the app to the service")
    p.add_argument("--faults", help="only these, by their first words, separated by commas")
    p.add_argument("--patience", type=float, default=90, help="seconds that a fault may hold things up")
    p.add_argument(
        "--gpu-delay", type=float, default=0, help="seconds from the service to the model, each way"
    )
    p.add_argument(
        "--gpu-bandwidth", type=float, default=0, help="MB per second to the model; 0 for no limit"
    )
    p.add_argument("--web", action="store_true", help="the app is a web page; needs Playwright with Chromium")
    p.add_argument("--webrtc", action="store_true", help="the app connects over WebRTC")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--log", default="/tmp/pipes.log", help="where the service's own log goes")
    return p


async def main(
    a: argparse.Namespace,
    module: str = "openpersist.server.app",
    more_env: Callable[[str, str], dict] = lambda folder, model: {"SESSIONS_FILE": f"{folder}/sessions.db"},
    more_faults: dict[str, Callable[[], Awaitable[None]]] | None = None,
    model: Model | None = None,
) -> None:
    """`more_env` is given a folder and the address of the model. `model` is one that does more than ours."""
    random.seed(a.seed)
    started = time.perf_counter()
    counted: list[tuple[float, int]] = []
    disturbed: list[tuple[float, float]] = []
    failures = []

    async def count(number: int) -> int:
        counted.append((time.perf_counter(), number))
        return number

    async def picture() -> bytes:
        if a.webrtc:
            return clock()
        return b"\xff\xd8" + f"{time.perf_counter():020.6f}".encode() + FRAME

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:  # Windows frees a killed one late
        model = model or Model()
        page = WebPage(count, "webrtc" if a.webrtc else "websocket") if a.web else None
        way = Network(await model.serve(), a.gpu_delay, a.gpu_bandwidth * 1e6)
        at = f"http://127.0.0.1:{await way.serve()}"
        port = random.SystemRandom().randrange(
            20_000, 30_000
        )  # not from the seed, so that two runs can go on at once
        service = Service(
            module,
            {
                "ENGINE_URL": at,
                "MODEL": "stand-in",
                "HEARS": "1",
                "ORIGINS": await page.serve() if page else "",
                "PORT": str(port),
                "METRICS_PORT": str(port + 10_000),
                **more_env(folder, at),
            },
            a.log,
        )
        network = Network(port, a.delay, a.bandwidth * 1e6)
        address = f"ws://127.0.0.1:{await network.serve()}"
        if page:
            page.udp = network.udp

        async def crash():
            await service.crash()
            await service.start()

        async def slow_crash():
            await service.crash()
            await asyncio.sleep(8)
            await service.start()

        async def cut():
            network.cut()

        async def stall():
            network.open.clear()
            await asyncio.sleep(random.uniform(3, 25))
            network.open.set()

        async def away():
            model.mode = "away"
            await asyncio.sleep(8)
            model.mode = "ok"

        async def hang():
            model.mode = "hangs"
            await asyncio.sleep(3)
            model.mode = "ok"

        async def break_off():
            model.mode = "breaks off"

        async def busy():
            model.mode = "too busy"
            await asyncio.sleep(8)
            model.mode = "ok"

        async def comments():
            model.mode = "only comments"
            await asyncio.sleep(3)
            model.mode = "ok"

        async def end_early():
            model.mode = "ends early"

        faults = {
            "service crashes": crash,
            "service away for 8 s": slow_crash,
            "connection cut": cut,
            "network silent for 3 to 25 s": stall,
            "model server away for 8 s": away,
            "model server hangs on a request": hang,
            "model server breaks off": break_off,
            "model server ends early": end_early,
            "model server is too busy for 8 s": busy,
            "model server only sends comments": comments,
            **(more_faults or {}),
        }
        if a.faults:
            faults = {k: v for k, v in faults.items() if k.startswith(tuple(a.faults.split(",")))}
        said = 0

        async def talk(live) -> None:
            nonlocal said
            while True:
                await asyncio.sleep(random.uniform(1, 4))
                said += 1
                await live.say(f"say {said}.", answer=False)
                if said % 4 == 0:
                    await live.speak()

        async def goes_on(since: int) -> bool:
            with suppress(TimeoutError):
                async with asyncio.timeout(a.patience):
                    while len(counted) < since + 3:
                        if live._failure:
                            return False
                        await asyncio.sleep(0.01)
                    return True
            return False

        await service.start()
        await asyncio.sleep(2)
        memory = []
        try:
            way_in = "webrtc" if a.webrtc else "websocket"
            async with (
                page.open(address) if page else python_app(address, count, picture, way_in, network.udp)
            ) as live:
                await live.answer()
                talking = asyncio.create_task(talk(live))
                if not await goes_on(0):
                    failures.append("it never started")
                memory.append(service.memory())
                order = itertools.cycle(random.sample(sorted(faults), len(faults)))
                took: dict[str, list[float]] = {}
                while not failures and time.perf_counter() - started < a.minutes * 60:
                    await asyncio.sleep(a.every or 5)
                    if not a.every:
                        continue
                    name, began = next(order), time.perf_counter()
                    await faults[name]()
                    over = time.perf_counter()
                    if not await goes_on(len(counted)):
                        failures.append(f"after '{name}' the session did not go on: {live._failure}")
                    now = time.perf_counter()
                    disturbed.append((began, now + 1))
                    first = next((at for at, _ in counted if at > over), now)
                    took.setdefault(name, []).append(first - over)
                    print(
                        f"[{now - started:5.0f} s] {name}: goes on {first - over:.1f} s after it was over",
                        flush=True,
                    )
                talking.cancel()
                if not failures:  # one last answer that has seen everything
                    await live.say(f"say {said + 1}.", answer=False)
                    said += 1
                    await goes_on(len(counted) + 5)
                memory.append(service.memory())
        except openpersist.SessionError as e:
            failures.append(f"the session ended: {e}")
        finally:
            await service.crash()

    numbers = [number for _, number in counted]
    if numbers != list(range(1, len(numbers) + 1)):
        failures.append(
            f"calls lost, doubled or out of order: {[(i + 1, n) for i, n in enumerate(numbers) if n != i + 1][:5]}"
        )
    if lost := sorted(set(range(1, said + 1)) - model.seen):
        failures.append(f"said but never shown to the model: {lost[:20]}")
    failures += model.problems[:3]
    if model.deaf and not model.recordings:
        failures.append("no speech was written down")

    def quiet(at: float, until: float = 0) -> bool:
        return not any(began <= max(at, until) and at <= end for began, end in disturbed)

    print(f"\n{len(numbers)} calls and {said} messages in {time.perf_counter() - started:.0f} s")
    up = [model.reached[n] - at for at, n in counted if n in model.reached and quiet(at, model.reached[n])]
    down = [at - model.answered[n] for at, n in counted if n in model.answered and quiet(at)]
    show("from a call's result to the model", up)
    show("from the model's answer to the app", down)
    show("age of the picture when the model gets it", [age for at, age in model.ages if quiet(at)])
    print(f"memory of the service: {' to '.join(f'{m:.0f}' for m in memory)} MB")
    for failure in failures:
        print("FAILED:", failure)
    sys.exit(bool(failures))


def show(what: str, values: list[float]) -> None:
    if len(values) > 1:
        cuts = statistics.quantiles(values, n=20)
        print(f"{what}: median {cuts[9]:.3f} s, 95% within {cuts[18]:.3f} s, slowest {max(values):.3f} s")


if __name__ == "__main__":
    asyncio.run(main(options().parse_args()))
