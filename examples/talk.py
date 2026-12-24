"""Shows a live session a browser window, lets it hear you, and carries out the actions it asks for.

    python examples/talk.py http://127.0.0.1:8000/demo.html --mic

Type a line at any time to say it in writing. `--say FILE.wav` plays a recording in place of the microphone.
The functions below belong to this example, not to the server: change them, and the model can do something else.
"""

import argparse
import asyncio
import sys
import threading
import time
import wave
from contextlib import suppress
from typing import Annotated, Literal

from playwright.async_api import Error as PlaywrightError

import openpersist
from openpersist.client.browser import Browser

INSTRUCTIONS = """You see the user's browser window live and hear the user. Do what they ask with your tools, one step at a time.
If something has to finish first, call keep_watching. When everything is done, or if they only asked a question, answer in one short sentence."""

X = Annotated[int, "0 is the left edge and 1000 the right", {"minimum": 0, "maximum": 1000}]
Y = Annotated[int, "0 is the top and 1000 the bottom", {"minimum": 0, "maximum": 1000}]
CHUNK_MS = 100
MIC_RATE = 24_000


def actions(browser: Browser, note) -> list:
    """What the model can do in the window."""

    async def act(name: str, **arguments) -> str:
        output = await try_to(name, arguments)
        note(f"{name} {arguments}: {output}")
        return output

    async def try_to(name: str, arguments: dict) -> str:
        try:
            if label := await browser.risk(name, arguments):
                # One reader of the keyboard is enough for an example, so it refuses where a real app would ask.
                return f'refused: "{label}" needs the user, who has to press it themselves'
            before = await browser.picture()
            await browser.act(name, arguments)
            await asyncio.sleep(0.3)
            return "ok" if await browser.picture() != before else "done, but the screen did not change"
        except PlaywrightError as e:
            return f"failed: {str(e).splitlines()[0][:200]}"

    async def click(x: X, y: Y) -> str:
        """Press at a point in the window."""
        return await act("click", x=x, y=y)

    async def type(text: str) -> str:
        """Type into the field that has focus."""
        return await act("type", text=text)

    async def key(key: Literal["Enter", "Tab", "Escape", "Backspace"]) -> str:
        """Press a key."""
        return await act("key", key=key)

    async def scroll(direction: Literal["up", "down"]) -> str:
        """Scroll the page."""
        return await act("scroll", direction=direction)

    return [click, type, key, scroll]


def recording(path: str) -> tuple[int, bytes]:
    with wave.open(path) as file:
        if (file.getnchannels(), file.getsampwidth()) != (1, 2):
            sys.exit("The recording must be a 16-bit mono WAV file.")
        return file.getframerate(), file.readframes(file.getnframes())


async def play(live, rate: int, pcm: bytes) -> None:
    """At the speed of real speech, with silence after it, as a microphone would."""
    size = rate * CHUNK_MS // 1000 * 2
    pcm += bytes(10 * size)
    for i in range(0, len(pcm), size):
        await live.hear(pcm[i : i + size])
        await asyncio.sleep(CHUNK_MS / 1000)


async def hear_microphone(live) -> None:
    import sounddevice  # pip install sounddevice

    loop, chunks = asyncio.get_running_loop(), asyncio.Queue()
    with sounddevice.RawInputStream(
        samplerate=MIC_RATE,
        blocksize=MIC_RATE * CHUNK_MS // 1000,
        channels=1,
        dtype="int16",
        callback=lambda data, *_: loop.call_soon_threadsafe(chunks.put_nowait, bytes(data)),
    ):
        while True:
            await live.hear(await chunks.get())


async def read_lines(live) -> None:
    loop, lines = asyncio.get_running_loop(), asyncio.Queue()

    def read() -> None:
        for line in sys.stdin:
            loop.call_soon_threadsafe(lines.put_nowait, line.strip())

    threading.Thread(target=read, daemon=True).start()
    while True:
        if line := await lines.get():
            await live.say(line)


async def run(a) -> None:
    started = time.monotonic()

    def note(text: str) -> None:
        print(f"[{time.monotonic() - started:6.1f} s] {text}", flush=True)

    rate, pcm = recording(a.say) if a.say else (MIC_RATE, b"")
    async with (
        Browser(a.url, headless=a.headless, record_to=a.record) as browser,
        openpersist.connect(
            a.model, server=a.server, instructions=INSTRUCTIONS, tools=actions(browser, note), rate=rate
        ) as live,
    ):
        note(f"session {live.id}")
        live.watch(browser.picture)
        jobs = [read_lines(live)]
        if a.mic:
            jobs.append(hear_microphone(live))
        if a.text:
            await live.say(a.text, answer=not a.say)  # with a recording, the pause after it asks
        if a.say:
            jobs.append(play(live, rate, pcm))
        tasks = [asyncio.create_task(job) for job in jobs]
        try:
            async for event in live:
                match event["type"]:
                    case "input_audio_buffer.speech_started":
                        note("speech started")
                    case "conversation.item.input_audio_transcription.completed":
                        note(f"you said: {event['transcript']}")
                    case "response.output_text.done":
                        note(f"model: {event['text']}")
                    case "error":
                        note(f"error: {event['error']['message']}")
                    case "response.done" if a.once:
                        output = event["response"]["output"]
                        if output and all(item["type"] == "message" for item in output):
                            return
        finally:
            for task in tasks:
                task.cancel()
            for result in await asyncio.gather(*tasks, return_exceptions=True):
                if isinstance(result, Exception):
                    print(f"stopped early: {result!r}", file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("url", help="the page to open")
    p.add_argument(
        "--mic", action="store_true", help="listen to the microphone; needs `pip install sounddevice`"
    )
    p.add_argument("--say", metavar="FILE", help="play this 16-bit mono WAV file as if it were spoken")
    p.add_argument("--text", help="something to say in writing at the start")
    p.add_argument("--once", action="store_true", help="stop when the model answers without an action")
    p.add_argument("--server", default="ws://127.0.0.1:8080")
    p.add_argument("--model", default="", help="needed if the server has several")
    p.add_argument("--record", metavar="FOLDER", help="save a video of the window there")
    p.add_argument("--headless", action="store_true")
    a = p.parse_args()
    if a.mic and a.say:
        p.error("use --mic or --say, not both")
    try:
        with suppress(KeyboardInterrupt):
            asyncio.run(run(a))
    except openpersist.SessionError as e:
        sys.exit(f"The session ended: {e}")


if __name__ == "__main__":
    main()
