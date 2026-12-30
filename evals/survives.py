"""What does a session survive? One disturbance at a time, with our own clients, and what came of it.

    python evals/survives.py                      # every case, with the Python client and with a page in Chromium
    python evals/survives.py --only speech call   # those whose name has one of these in it
    python evals/survives.py --clients python --transport webrtc
    python evals/survives.py --clients beside     # with `openpersist up --at wss://...` between the client and the line

Needs no GPU. The model is a stand-in that does as each case says, so what goes wrong is openpersist's doing. `pipes.py`
looks for what gets lost in a long session, where faults follow each other. This looks at what each one costs.
"""

import argparse
import asyncio
import base64
import io
import json
import pipes
import re
import sys
import tempfile
import time
import wave
from array import array
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from PIL import Image, ImageDraw

import openpersist
from openpersist.client.session import SessionError
from openpersist.server.app import Service
from openpersist.server.engine import ModelServer, Piece, Reply
from openpersist.server.relay import relaying
from openpersist.server.store import FileStore

RATE = 16_000
SPEECH = Path(__file__).parent / "speech"
THINKS = 0.3  # seconds until the stand-in answers
WRITES = 0.4  # seconds until it has written speech down
WHERE = {"left": 250, "right": 750}  # of 1000, where the button is
WAIT = Piece(call=0, name="keep_watching", arguments="{}")


def speech(name: str) -> bytes:
    with wave.open(str(SPEECH / f"{name}.wav")) as file:
        return file.readframes(file.getnframes())


def loud(pcm: bytes, rate: int) -> float:
    """Seconds of it in which something is heard."""
    samples, step = array("h", pcm), rate // 50
    windows = (samples[i : i + step] for i in range(0, len(samples) - step, step))
    return sum(sum(map(abs, w)) / step > 300 for w in windows) / 50


class Model(ModelServer):
    """`decide` is given the newest picture's button, what was heard, and the results so far, and returns calls or text."""

    model, hears = "stand-in", True

    def __init__(self, decide: Callable[..., list[int] | str | None], said: bytes):
        self.decide, self.whole, self.heard = decide, loud(said, RATE), []
        self.asked = 0

    async def complete(self, messages, max_tokens, pattern=None, customer="", session=""):
        """Writes down how much of the recording arrived."""
        await asyncio.sleep(WRITES)
        seconds = 0
        for part in messages[0]["content"]:
            if part["type"] == "input_audio":
                with wave.open(io.BytesIO(base64.b64decode(part["input_audio"]["data"]))) as file:
                    seconds += loud(file.readframes(file.getnframes()), file.getframerate())
        return Reply(f"heard {100 * seconds / self.whole:.0f}%")

    async def stream(self, messages, tools, customer="", session="", **_):
        self.asked += 1
        place, results = None, []
        text = json.dumps([m for m in messages if m["role"] == "user"])
        self.heard = [int(share) for share in re.findall(r"heard (\d+)%", text)]
        for message in messages:
            if message["role"] == "tool":
                results.append(message["content"])
            for part in message["content"] if message["role"] == "user" else ():
                if part["type"] == "image_url":
                    place = where(part["image_url"]["url"])
        await asyncio.sleep(THINKS)
        decided = self.decide(place, self.heard, results)
        if isinstance(decided, str):
            yield decided
        elif decided:
            for i, x in enumerate(decided):
                yield Piece(call=i, name="click", arguments=json.dumps({"x": x, "y": 500}))
        else:
            yield WAIT


def screen(place: str) -> bytes:
    """A page with one button."""
    image = Image.new("RGB", (1000, 600), "white")
    x = WHERE[place]
    ImageDraw.Draw(image).rectangle((x - 60, 270, x + 60, 330), fill="navy")
    file = io.BytesIO()
    image.save(file, "PNG")
    return file.getvalue()


def where(url: str) -> str:
    image = Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).convert("L")
    return min(
        WHERE, key=lambda place: image.getpixel((WHERE[place] * image.width // 1000, image.height // 2))
    )


class Line(pipes.Network):
    """`lose` is what happens when a laptop changes its network: what was open falls silent, and nobody is told."""

    def __init__(self, port: int):
        super().__init__(port, 0.02, 0)
        self.away, self.lost = False, set()

    async def _connection(self, reader, writer) -> None:
        if self.away:
            writer.transport.abort()
            return
        await super()._connection(reader, writer)

    async def _pass(self, reader, writer, bandwidth: float) -> None:
        with suppress(OSError):
            while data := await reader.read(65_536):
                await asyncio.sleep(self.delay)
                if reader in self.lost:
                    await asyncio.sleep(3600)
                writer.write(data)
                self.known.add(reader)

    known: set = set()  # noqa: RUF012

    async def lose(self, seconds: float = 0) -> None:
        self.lost |= self.known
        for call in self.calls:
            call.set()
        self.away = bool(seconds)
        await asyncio.sleep(seconds)
        self.away = False


class App:
    """What an app would keep: the screen, and what was clicked and when."""

    def __init__(self, takes: float = 0):
        self.place, self.takes, self.clicks = "left", takes, []

    async def click(self, x: int, y: int) -> str:
        self.clicks.append((time.monotonic(), x, self.place))
        await asyncio.sleep(self.takes)
        return "clicked"

    async def picture(self) -> bytes:
        return screen(self.place)

    def after(self, moment: float) -> float | None:
        """Seconds until the next click."""
        return next((at - moment for at, _, _ in self.clicks if at > moment), None)


@asynccontextmanager
async def in_python(address: str, app: App, transport: str, line: Line):
    async def click(x: int, y: int) -> str:
        """Clicks there."""
        return await app.click(x, y)

    async def microphone(live) -> None:
        """It is on all the time, as a real one is."""
        began, piece = time.monotonic(), RATE // 20 * 2
        for i in range(10**6):
            sound, live.waiting = live.waiting[:piece], live.waiting[piece:]
            await live.hear(sound.ljust(piece, b"\0"))
            await asyncio.sleep(max(0, began + (i + 1) / 20 - time.monotonic()))

    async with (
        through(line),
        openpersist.connect(
            "stand-in", server=address, tools=[openpersist.aims(click)], rate=RATE, transport=transport
        ) as live,
    ):
        live.waiting = b""
        live.watch(app.picture, every=0.2)
        hearing = asyncio.create_task(microphone(live))

        async def speak(name: str) -> None:
            live.waiting += speech(name)
            await asyncio.sleep(len(speech(name)) / 2 / RATE)

        async def texts() -> list[str]:
            got = []

            async def read() -> None:
                async for event in live:
                    if event["type"] == "response.output_text.done":
                        got.append(event["text"])

            live.reading = asyncio.create_task(read())
            return got

        live.speak, live.texts = speak, texts
        try:
            yield live
        finally:
            hearing.cancel()


@asynccontextmanager
async def through(line: Line):
    """The calls of the Python client go through our line too."""
    if not openpersist.client.session.rtc:
        yield
        return
    from openpersist.client import rtc

    plain = rtc.Line

    class Through(plain):
        async def _offer(self) -> str:
            lines = (await super()._offer()).splitlines(keepends=True)
            return "".join(x for x in lines if not x.startswith("a=candidate:"))

        async def _set_answer(self, sdp: str) -> None:
            first = next(x for x in sdp.splitlines() if x.startswith("a=candidate:"))
            host, port = first.split()[4:6]
            other = await line.udp(host, int(port))
            lines = sdp.splitlines(keepends=True)
            kept = [x for x in lines if not x.startswith("a=candidate:") or f" {host} {port} " in x]
            await super()._set_answer("".join(kept).replace(f"{host} {port} ", f"{host} {other} "))

    rtc.Line = Through
    try:
        yield
    finally:
        rtc.Line = plain


PAGE = (
    pipes.PAGE.split("const bytes")[0]
    + """
    const bytes = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
    const whole = { type: "integer" };
    const parameters = { type: "object", properties: { x: whole, y: whole }, required: ["x", "y"] };
    const click = { name: "click", description: "Clicks there.", parameters, aims: true, run: ({ x, y }) => clicked(x, y) };
    window.live = await connect({ server, transport, model: "stand-in", tools: [click] });
    live.on("closed", ({ error }) => ended(error.message));
    live.watch(picture, { every: 0.2 });
    const context = new AudioContext();
    const microphone = context.createMediaStreamDestination();
    window.speak = (clip) => {
        const samples = new Int16Array(bytes(clip).buffer);
        const buffer = context.createBuffer(1, samples.length, 16000);
        buffer.copyToChannel(Float32Array.from(samples, (s) => s / 32768), 0);
        const source = new AudioBufferSourceNode(context, { buffer });
        source.connect(microphone);
        source.start();
    };
    await live.listen(microphone.stream);
}"""
)


class Page(pipes.WebPage):
    def __init__(self, app: App, transport: str, line: Line):
        self.app, self._transport, self.udp, self._failure = app, transport, line.udp, None

    @asynccontextmanager
    async def open(self, address: str):
        from playwright.async_api import async_playwright

        async def picture() -> str:
            return "data:image/png;base64," + base64.b64encode(await self.app.picture()).decode()

        def ended(why: str) -> None:
            self._failure = why

        async with async_playwright() as p:
            browser = await p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
            self.page = await browser.new_page()
            ours = {"clicked": self.app.click, "picture": picture, "ended": ended, "udp": self.udp}
            for name, function in ours.items():
                await self.page.expose_function(name, function)
            await self.page.goto(self._origin)
            await self.page.evaluate(PAGE, [address, 0, "", "", self._transport])
            yield self
            await browser.close()

    async def say(self, text: str, answer: bool = True) -> None:
        await self.page.evaluate("([text, answer]) => { live.say(text, { answer }) }", [text, answer])

    async def texts(self) -> list[str]:
        got = []
        await self.page.expose_function("answered", lambda text: got.append(text))
        await self.page.evaluate(
            "() => { live.on('response.output_text.done', ({ text }) => answered(text)) }"
        )
        return got

    async def stop(self) -> None:
        await self.page.evaluate("live.stop()")

    async def speak(self, name: str) -> None:
        await self.page.evaluate("(clip) => speak(clip)", base64.b64encode(speech(name)).decode())
        await asyncio.sleep(len(speech(name)) / 2 / RATE)


class Setting:
    """Everything around one session."""

    def __init__(self, client: str, transport: str):
        self.client, self.transport = client, transport

    @asynccontextmanager
    async def session(self, decide, said: str = "status", takes: float = 0):
        self.app, self.model = App(takes), Model(decide, speech(said))
        page = None
        with tempfile.TemporaryDirectory() as folder:
            store = FileStore(f"{folder}/sessions.db")
            await store.open()
            service = Service([self.model], store, origins=Anyone())
            async with service.serve("127.0.0.1", 0) as server:
                self.line = Line(server.sockets[0].getsockname()[1])
                address = f"ws://127.0.0.1:{await self.line.serve()}"
                if self.client == "beside":
                    async with relaying(address, 0) as beside:
                        near = f"ws://127.0.0.1:{beside.sockets[0].getsockname()[1]}"
                        async with in_python(near, self.app, self.transport, self.line) as live:
                            await asyncio.sleep(0.7)
                            yield live
                    await store.close()
                    return
                if self.client == "web":
                    page = Page(self.app, self.transport, self.line)
                    await page.serve()
                    opened = page.open(address)
                else:
                    opened = in_python(address, self.app, self.transport, self.line)
                async with opened as live:
                    await asyncio.sleep(0.7)
                    yield live
            await store.close()

    async def until(self, true: Callable[[], object], most: float = 30) -> float | None:
        """Seconds until something is so."""
        began = time.monotonic()
        while time.monotonic() - began < most:
            if true():
                return time.monotonic() - began
            await asyncio.sleep(0.01)
        return None


class Anyone:
    def __contains__(self, origin):
        return True


# The cases. Each returns whether it went well, and a number or a few words.


async def network_changes(s: Setting) -> tuple[bool, str]:
    """The laptop goes to another network while the model works. The new one is there at once."""
    async with s.session(lambda place, heard, results: [WHERE[place]], takes=0.1) as live:
        await live.say("Go on clicking.")
        await s.until(lambda: len(s.app.clicks) >= 3)
        await s.line.lose()
        began = time.monotonic()
        await asyncio.sleep(0.2)
        took = await s.until(lambda: s.app.after(began + 0.2))
        return took is not None and took < 10, _seconds(took)


async def _spoken(s: Setting, live, disturb: Awaitable) -> tuple[bool, str]:
    """Someone speaks and is answered once, by a model that has heard all of it."""
    began = time.monotonic()
    await asyncio.gather(live.speak("status"), disturb)
    took = await s.until(lambda: s.app.clicks, 25)
    if took is None:
        return False, f"no answer, heard {s.model.heard or 'nothing'}"
    await asyncio.sleep(1.5)
    heard, right = s.model.heard, len(s.app.clicks) == 1
    ok = right and len(heard) == 1 and heard[0] >= 85
    share = " + ".join(f"{h}%" for h in heard) or "nothing"
    return ok, f"{share} heard, {len(s.app.clicks)} answers, first after {s.app.clicks[0][0] - began:.1f} s"


def _answers_speech(place, heard, results):
    return [WHERE[place]] if heard and "clicked" not in results else None


async def speech_undisturbed(s: Setting) -> tuple[bool, str]:
    """Nothing happens, for comparison."""
    async with s.session(_answers_speech) as live:
        return await _spoken(s, live, asyncio.sleep(0))


async def speech_while_away(s: Setting) -> tuple[bool, str]:
    """All of it is said while there is no network, for 4 seconds."""
    async with s.session(_answers_speech) as live:
        going = asyncio.create_task(s.line.lose(4))
        await asyncio.sleep(0.5)
        return await _spoken(s, live, going)


async def speech_cut_in_the_middle(s: Setting) -> tuple[bool, str]:
    """The network goes for 3 seconds in the middle of a sentence."""
    async with s.session(_answers_speech) as live:

        async def cut():
            await asyncio.sleep(0.9)
            await s.line.lose(3)

        return await _spoken(s, live, cut())


async def speech_cut_after(s: Setting) -> tuple[bool, str]:
    """The network goes just after the last word, before it is written down."""
    async with s.session(_answers_speech) as live:

        async def cut():
            await asyncio.sleep(len(speech("status")) / 2 / RATE + 0.7)
            await s.line.lose(1)

        return await _spoken(s, live, cut())


async def answer_during_a_break(s: Setting) -> tuple[bool, str]:
    """Someone speaks, and the network goes for 3 seconds just after. The answer in words is complete before it is back."""
    async with s.session(lambda place, heard, results: f"Answer {s.model.asked}." if heard else None) as live:
        texts = await live.texts()
        await live.speak("status")
        await asyncio.sleep(0.7)
        await s.line.lose(3)
        await s.until(lambda: texts, 20)
        await asyncio.sleep(1.5)
        return texts == ["Answer 1."], f"the app got {' '.join(texts) or 'nothing'}"


async def call_from_before_a_break(s: Setting) -> tuple[bool, str]:
    """The model decides on a click, and the line is away for 8 seconds before it arrives. The button has moved since."""
    async with s.session(
        lambda place, heard, results: [WHERE[place]] if results.count("clicked") < 1 else None
    ) as live:
        await live.say("Click the button.")
        asked = await s.until(lambda: s.model.asked)
        assert asked is not None

        async def move():
            await asyncio.sleep(2)
            s.app.place = "right"

        await asyncio.gather(s.line.lose(8), move())
        await s.until(lambda: s.app.clicks, 25)
        await asyncio.sleep(1)
        return _aimed_well(s)


async def button_moves(s: Setting) -> tuple[bool, str]:
    """The button moves while the model is deciding."""
    async with s.session(
        lambda place, heard, results: [WHERE[place]] if results.count("clicked") < 1 else None
    ) as live:
        await live.say("Click the button.")
        await s.until(lambda: s.model.asked)
        await asyncio.sleep(0.1)
        s.app.place = "right"
        await s.until(lambda: s.app.clicks, 10)
        await asyncio.sleep(1)
        return _aimed_well(s)


def _aimed_well(s: Setting) -> tuple[bool, str]:
    wrong = sum(x != WHERE[place] for _, x, place in s.app.clicks)
    return bool(s.app.clicks) and not wrong, f"{wrong} of {len(s.app.clicks)} clicks at an old place"


async def words_during_five_calls(s: Setting) -> tuple[bool, str]:
    """The model asked for five clicks at once, and someone speaks up during the first."""
    five = lambda place, heard, results: None if results or heard else [250, 251, 252, 253, 254]
    async with s.session(five, takes=1) as live:
        await live.say("Click five times.")
        await s.until(lambda: s.app.clicks)
        began = time.monotonic()
        await live.speak("status")
        await asyncio.sleep(4.5)
        late = [at - began for at, _, _ in s.app.clicks if at - began > 1.5]
        return not late, f"{len(late)} of 4 clicks still came after they spoke up"


async def stop_during_five_calls(s: Setting) -> tuple[bool, str]:
    """The same, and the app calls `stop`."""
    five = lambda place, heard, results: None if results or heard else [250, 251, 252, 253, 254]
    async with s.session(five, takes=1) as live:
        await live.say("Click five times.")
        await s.until(lambda: s.app.clicks)
        await live.stop()
        await asyncio.sleep(4.5)
        return len(s.app.clicks) == 1, f"{len(s.app.clicks) - 1} of 4 clicks still came"


async def away_for_long(s: Setting) -> tuple[bool, str]:
    """No network for 2.5 minutes."""
    async with s.session(lambda place, heard, results: [WHERE[place]], takes=0.5) as live:
        await live.say("Go on clicking.")
        await s.until(lambda: len(s.app.clicks) >= 2)
        for flow in list(s.line.flows):
            for end in flow:
                end.transport.abort()
        await s.line.lose(150)
        back = time.monotonic()
        took = await s.until(lambda: s.app.after(back), 30)
        return took is not None, _seconds(took) if took is not None else f"over for good: {live._failure}"


CASES = [
    network_changes,
    speech_undisturbed,
    speech_while_away,
    speech_cut_in_the_middle,
    speech_cut_after,
    answer_during_a_break,
    call_from_before_a_break,
    button_moves,
    words_during_five_calls,
    stop_during_five_calls,
    away_for_long,
]


def _seconds(took: float | None) -> str:
    return "never" if took is None else f"goes on after {took:.1f} s"


async def run(case, client: str, transport: str, gate: asyncio.Semaphore) -> tuple[bool, str]:
    async with gate:
        try:
            return await asyncio.wait_for(case(Setting(client, transport)), 240)
        except (SessionError, TimeoutError) as e:
            return False, f"{type(e).__name__}: {e}"


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--clients", nargs="+", default=["python", "web", "beside"], choices=["python", "web", "beside"]
    )
    p.add_argument("--transport", default="websocket", choices=["websocket", "webrtc"])
    p.add_argument("--only", nargs="+", default=[""])
    p.add_argument("--times", type=int, default=1)
    p.add_argument("--at-once", type=int, default=4)
    a = p.parse_args()
    gate = asyncio.Semaphore(a.at_once)
    cases = [c for c in CASES if any(part in c.__name__ for part in a.only)]
    asked = [(c, client) for c in cases for client in a.clients for _ in range(a.times)]
    results = await asyncio.gather(*(run(c, client, a.transport, gate) for c, client in asked))
    failed = 0
    for case in cases:
        print(f"\n{case.__name__.replace('_', ' ')}: {case.__doc__}")
        for client in a.clients:
            mine = [r for (c, k), r in zip(asked, results, strict=True) if c is case and k == client]
            good = sum(ok for ok, _ in mine)
            failed += len(mine) - good
            print(
                f"  {client:7} {good} of {len(mine)}   {'; '.join(dict.fromkeys(what for _, what in mine))}"
            )
    sys.exit(bool(failed))


if __name__ == "__main__":
    asyncio.run(main())
