"""Talks over a model while it speaks. The microphone and the loudspeakers are pretend ones, so nobody has to listen.

    openpersist up                                  # in another terminal
    python evals/talkover.py --times 5

It asks for five sentences about Paris, lets the answer play for 3 to 7 seconds, and then says one of these over it, in
another voice:

    change    "Make it Lisbon instead."               what comes next should be about Lisbon
    question  "What is seventeen plus twenty five?"   it should say 42
    stop      "Stop, that is enough."                 it should not go on about Paris
    nod       "Uh huh."                               it should go on, and not begin again
    cough     half a second of noise                  it should play on, as if nothing was

For each it says how often that went right, how long it took until the loudspeakers were silent, counted from the first
sound of what was said, and how long until they said something new, counted from the last.
"""

import argparse
import asyncio
import json
import random
import re
import statistics
import threading
import time
from itertools import pairwise
from pathlib import Path

import numpy

import openpersist
from openpersist.client import session
from openpersist.client.playback import RATE
from openpersist.server import fetch, local
from openpersist.server.voice import Voice

SAID = {
    "change": "Make it Lisbon instead.",
    "question": "What is seventeen plus twenty five?",
    "stop": "Stop, that is enough.",
    "nod": "Uh huh.",
    "cough": "",
}
PIECE = 0.02  # seconds
LISBON = re.compile(r"Lisbon|Alfama|Bel[eé]m|Baixa|Chiado|Bairro Alto|Tagus")  # not every answer names it
PARIS = re.compile(r"Paris|Eiffel|Louvre|Seine|Montmartre|Notre")


class Pretend:
    """Loudspeakers that write down when they made a sound."""

    last = None

    def __init__(self, playback, device=None):
        Pretend.last, self.playback, self.sounds = self, playback, []
        self.task = asyncio.create_task(self.play())

    async def play(self):
        at = time.monotonic()
        while True:
            if any(self.playback.take(int(RATE * 2 * PIECE))):
                self.sounds.append(time.monotonic())
            at += PIECE
            await asyncio.sleep(max(0, at - time.monotonic()))

    def close(self):
        self.task.cancel()


async def speak(live, pcm, then=1.5):
    """As a microphone would send it. Gives when the first and the last of it was sent."""
    first, at = time.monotonic(), time.monotonic()
    last = first + len(pcm) / 2 / RATE
    pcm += bytes(int(RATE * then) * 2)
    for i in range(0, len(pcm), RATE // 10):  # 0.05 s
        await live.hear(pcm[i : i + RATE // 10])
        at += 0.05
        await asyncio.sleep(max(0, at - time.monotonic()))
    return first, last


def repeats(before, after, words):
    """Whether it says that many words in a row of what was written before."""
    first, then = (re.findall(r"[a-z']+", text.lower()) for text in (before, after))
    known = {tuple(first[i : i + words]) for i in range(len(first) - words + 1)}
    return any(tuple(then[i : i + words]) in known for i in range(len(then) - words + 1))


async def once(asked, sounds, kind, dice):
    items, events, heard, open_ones = {}, [], [], set()
    async with openpersist.connect(
        asked.model,
        server=asked.server,
        voice="F1",
        duplex=asked.duplex == "on",
        instructions="You talk with the user. Your answers are read aloud, so write plain sentences.",
    ) as live:
        live.speak()
        speakers = Pretend.last

        async def read():
            async for event in live:
                name = event["type"]
                if name == "response.output_audio_transcript.delta":
                    items[event["item_id"]] = items.get(event["item_id"], "") + event["delta"]
                elif name == "response.created":
                    open_ones.add(event["response"]["id"])
                elif name == "response.done":
                    open_ones.discard(event["response"]["id"])
                elif name.endswith("input_audio_transcription.completed"):
                    heard.append(event["transcript"])
                elif name in ("conversation.item.truncated", "error"):
                    events.append([name, event.get("audio_end_ms"), str(event.get("error", ""))])

        reading = asyncio.create_task(read())
        await speak(live, sounds["ask"])
        async with asyncio.timeout(60):
            while not speakers.sounds:
                await asyncio.sleep(0.01)
        await asyncio.sleep(dice.uniform(3, 7))
        before = dict(items)
        first, last = await speak(live, sounds[kind])
        await asyncio.sleep(1)
        while open_ones or time.monotonic() - max(speakers.sounds[-1], last) < asked.rest:
            await asyncio.sleep(0.1)
        reading.cancel()
        # It is silent once nothing came for a quarter of a second, and anything after that is new.
        since = [t for t in speakers.sounds if t > first]
        gaps = [i for i, (a, b) in enumerate(pairwise(since)) if b - a > 0.25]
        quiet = (since[gaps[0]] if gaps else since[-1] if since else first) - first
        new = since[gaps[0] + 1] - last if gaps else None
    after = " ".join(text for id, text in items.items() if id not in before)
    good = {
        "change": bool(LISBON.search(after)) and not PARIS.search(after[len(after) // 2 :]),
        "question": "42" in after or "forty-two" in after.lower() or "forty two" in after.lower(),
        "stop": len(after.split()) <= 30 and not PARIS.search(after),
        # Without words in it, it plays on where it was, which is best.
        "nod": not (repeats(" ".join(before.values())[:80], after, 5) or "sorry" in after)
        if after
        else not events,
        "cough": not after and len(events) == 0,
    }[kind]
    return (
        good,
        quiet,
        new,
        {"heard": heard, "before": list(before.values()), "after": after, "events": events},
    )


async def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--server", default="ws://127.0.0.1:8080")
    parser.add_argument("--model")
    parser.add_argument("--times", type=int, default=5)
    parser.add_argument("--rest", type=float, default=4.0, help="seconds of silence that end a try")
    parser.add_argument("--duplex", choices=("on", "off"), default="on")
    parser.add_argument("--only", default="")
    parser.add_argument("--folder", type=Path, default=local.folder(), help="as for `openpersist up`")
    parser.add_argument("--out", type=Path)
    asked = parser.parse_args()
    session.Speakers = Pretend
    here = threading.Event()
    here.set()
    voice = local._speech(Voice, "supertonic-3", asked.folder, fetch.Fetcher(), here)
    sounds = {kind: await voice.say(text, "M3") for kind, text in SAID.items() if text}
    sounds["ask"] = await voice.say("Tell me in five sentences what I can do in Paris.", "M3")
    noise = numpy.random.default_rng(1).normal(0, 4_000, RATE // 2)
    sounds["cough"] = noise.clip(-32_768, 32_767).astype(numpy.int16).tobytes()
    results = []
    for kind in SAID:
        if asked.only and kind not in asked.only.split(","):
            continue
        dice, good, silences, waits = random.Random(7), 0, [], []
        for i in range(asked.times):
            right, quiet, new, about = await once(asked, sounds, kind, dice)
            good += right
            silences.append(quiet)
            waits += [new] if new is not None else []
            results.append({"kind": kind, "try": i, "right": right, "silent": quiet, "new": new, **about})
        new = f"{statistics.median(waits):.2f} s" if waits else "never"
        print(
            f"{kind:9} right {good} of {asked.times}, silent after {statistics.median(silences):.2f} s, "
            f"something new after {new}",
            flush=True,
        )
        if asked.out:
            asked.out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
