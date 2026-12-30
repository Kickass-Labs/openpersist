"""Shows a live session a browser window, lets it hear you, and carries out the actions it asks for.

    pip install openpersist playwright && playwright install chromium
    python -m http.server 8000 --bind 127.0.0.1 --directory examples      # in a second terminal
    python examples/talk.py http://127.0.0.1:8000/demo.html --mic --model gemma-4-12b

Type a line at any time to say it in writing. `--say FILE.wav` plays a recording in place of the microphone.
The functions in window.py belong to this example, not to the server: change them, and the model can do something else.
"""

import argparse
import asyncio
import sys
import time
import wave
from contextlib import suppress

from window import Browser, functions

import openpersist

INSTRUCTIONS = """You see the user's browser window live and hear the user. Do what they ask with your tools, one step at a time.
If something has to finish first, call keep_watching. When everything is done, or if they only asked a question, answer in one short sentence."""

CHUNK_MS = 100
MIC_RATE = 24_000


async def leave_it(label: str) -> bool:
    """One reader of the keyboard is enough for an example, so it refuses where a real app would ask."""
    return False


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


async def run(a) -> None:
    started = time.monotonic()

    def note(text: str) -> None:
        print(f"[{time.monotonic() - started:6.1f} s] {text}", flush=True)

    rate, pcm = recording(a.say) if a.say else (MIC_RATE, b"")
    async with (
        Browser(a.url, headless=a.headless, record_to=a.record) as browser,
        openpersist.connect(
            a.model,
            server=a.server,
            instructions=INSTRUCTIONS,
            tools=functions(browser, leave_it, lambda *what: note(" ".join(map(str, what)))),
            rate=rate,
        ) as live,
    ):
        note(f"session {live.id}")
        live.watch(browser.picture)
        if a.mic:
            live.listen()
        live.read()
        jobs = []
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
    p.add_argument("--mic", action="store_true", help="listen to the microphone")
    p.add_argument("--say", metavar="FILE", help="play this 16-bit mono WAV file as if it were spoken")
    p.add_argument("--text", help="something to say in writing at the start")
    p.add_argument("--once", action="store_true", help="stop when the model answers without an action")
    p.add_argument("--server", default="ws://127.0.0.1:8080")
    p.add_argument("--model", default="", help="the server's first one if you leave it out")
    p.add_argument("--record", metavar="FOLDER", help="save a video of the window there")
    p.add_argument("--headless", action="store_true")
    a = p.parse_args()
    if a.mic and a.say:
        p.error("use --mic or --say, not both")
    try:
        with suppress(KeyboardInterrupt):
            asyncio.run(run(a))
    except (openpersist.SessionError, openpersist.DeviceError) as e:
        sys.exit(f"The session ended: {e}")


if __name__ == "__main__":
    main()
