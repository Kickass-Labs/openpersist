"""How soon the model answers, on a server that already runs, with one session.

    python evals/speed.py gemma-4-12b --speech evals/speech/status.wav

The model looks at a new screen each round and calls a function. How well it does that is counted, but not judged.
"""

import argparse
import asyncio
import random
import statistics
import struct
import time
import wave
import zlib

import openpersist

COLOURS = {"red": (200, 0, 0), "green": (20, 160, 60), "blue": (30, 70, 220), "yellow": (240, 210, 30)}
W, H = 1280, 736


def picture(colour: str, chance=random) -> bytes:
    """A grey screen with one coloured button, somewhere else each time."""
    x, y = chance.randrange(0, W - 300), chance.randrange(0, H - 120)
    plain, button = b"\xe8\xe8\xec" * W, bytes(COLOURS[colour])
    row = plain[: 3 * x] + button * 300 + plain[3 * (x + 300) :]
    rows = b"".join(b"\0" + (row if y <= i < y + 120 else plain) for i in range(H))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    size = struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", size)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--speech", help="a 16-bit mono WAV of a question")
    p.add_argument("--seed", type=int, default=1, help="another one gives other pictures")
    a = p.parse_args()
    chance = random.Random(a.seed)  # its own, because websockets takes numbers from the common one
    pressed = []

    async def press(colour: str) -> str:
        """Presses the button of this colour: red, green, blue or yellow."""
        pressed.append(colour)
        return "pressed"

    rate, clip = 24_000, b""
    if a.speech:
        with wave.open(a.speech) as file:
            rate, clip = file.getframerate(), file.readframes(file.getnframes())
    begins, wholes, right, again, spoken = [], [], 0, 0, []
    about = "You look at a screen with one button. When asked to press it, call press with its colour, then say Done."
    async with openpersist.connect(a.model, instructions=about, tools=[press], rate=rate) as live:
        events: asyncio.Queue = asyncio.Queue()

        async def read() -> None:
            async for event in live:
                events.put_nowait((time.perf_counter(), event))

        reading = asyncio.create_task(read())

        async def following(seconds: float = 60):
            """Events as they come, with their times. Ends after this many seconds, also if there are always more: a model
            that keeps watching a screen where nothing changes is asked again and again."""
            end = time.perf_counter() + seconds
            while True:
                try:
                    yield await asyncio.wait_for(events.get(), max(0, end - time.perf_counter()))
                except TimeoutError:
                    return

        for i in range(a.rounds):
            colour, before = chance.choice(list(COLOURS)), len(pressed)
            await live.see(picture(colour, chance))
            while not events.empty():
                events.get_nowait()
            asked = time.perf_counter()
            await live.say("Press the button.")
            begun = whole = None
            async for at, event in following():
                output = event.get("response", {}).get("output", [])
                if event["type"] == "response.output_item.added" and event["item"]["type"] == "function_call":
                    begun = begun or at - asked
                if event["type"] == "response.done":
                    if any(item["type"] == "function_call" for item in output):
                        whole = (
                            whole or at - asked
                        )  # slow models sometimes press again; that belongs to this round
                    elif output or whole:
                        break
            if begun and whole:
                begins.append(begun)
                wholes.append(whole)
            right += pressed[before : before + 1] == [colour]
            again += max(0, len(pressed) - before - 1)
            print(
                f"round {i + 1}: begins {begun}, whole {whole}, {pressed[before:]} for {colour}", flush=True
            )
        for _ in range(a.rounds // 2 if clip else 0):
            await asyncio.sleep(1)
            while not events.empty():
                events.get_nowait()
            sound = clip + bytes(rate * 2 * 3 // 2)  # 1.5 seconds of silence end the turn
            step = rate // 10 * 2
            for at in range(0, len(sound), step):
                await live.hear(sound[at : at + step])
                await asyncio.sleep(0.1)
            stopped = None
            async for at, event in following():
                if event["type"] == "input_audio_buffer.speech_stopped":
                    stopped = at
                if stopped and event["type"] == "response.done" and event["response"]["output"]:
                    spoken.append(at - stopped)
                    break
        reading.cancel()
    show("a call begins", begins)
    show("a call is whole", wholes)
    show("a call begins, first quarter", begins[: len(begins) // 4])
    show("a call begins, last quarter", begins[-(len(begins) // 4) :])
    show("the whole answer to speech, after the pause was noticed", spoken)
    print(f"right colour: {right} of {a.rounds}, pressed again {again} times")


def show(what: str, values: list[float]) -> None:
    if values:
        print(
            f"{what}: median {statistics.median(values) * 1000:.0f} ms, slowest {max(values) * 1000:.0f} ms, {len(values)} times"
        )


if __name__ == "__main__":
    asyncio.run(main())
