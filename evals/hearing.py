"""Does the service notice when someone starts and stops speaking, also in a noisy room or far from the microphone?

    python evals/hearing.py

Plays the recordings in evals/speech with made-up noise under them. No model and no GPU. For each way of listening it
counts requests that came out as exactly one recording that ends soon after the speech, and noise alone that was taken
for speech.
"""

import math
import random
import time
import wave
from array import array
from pathlib import Path

from openpersist.server import audio
from openpersist.server.audio import Ear, Loudness, Voice

RATE = 16_000
PAUSE = 500  # ms
ROOM = 3  # seconds of noise before and after


def hum(n: int) -> list[float]:
    """A fan: low, steady noise."""
    value, out = 0.0, []
    for _ in range(n):
        value = 0.97 * value + random.gauss(0, 1)
        out.append(value)
    return out


def hiss(n: int) -> list[float]:
    return [random.gauss(0, 1) for _ in range(n)]


def typing(n: int) -> list[float]:
    out = [0.0] * n
    for start in range(0, n - 800, RATE // 6):
        at = start + random.randrange(800)
        for i in range(min(600, n - at)):
            out[at + i] = random.gauss(0, 1) * math.exp(-i / 120)
    return out


def tune(n: int) -> list[float]:
    notes = [random.choice((262, 294, 330, 392, 440, 523)) for _ in range(n // 4000 + 1)]
    return [
        sum(math.sin(2 * math.pi * notes[i // 4000] * k * i / RATE) / k for k in (1, 2, 3)) for i in range(n)
    ]


def level(samples) -> float:
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def mix(speech: array, noise: list[float], loud: float, below: float) -> tuple[bytes, float]:
    """Speech at this level, and noise so many dB below it. Returns the sound and when the speech is over."""
    lead = ROOM * RATE
    gain, under = loud / level(speech), loud * 10 ** (-below / 20) / level(noise)
    out = [n * under for n in noise]
    for i, s in enumerate(speech):
        out[lead + i] += s * gain
    return array("h", (int(max(-32768, min(32767, s))) for s in out)).tobytes(), ROOM + len(speech) / RATE


def listen(ear: Ear, pcm: bytes) -> list[tuple[str, float]]:
    step, events = RATE // 10 * 2, []
    for i in range(0, len(pcm), step):
        for what in ear.hear(pcm[i : i + step]):
            events.append((what, (i + step) / 2 / RATE))
            if what == "stopped":
                ear.take()
    return events


def main() -> None:
    clips = []
    for path in sorted((Path(__file__).parent / "speech").glob("*.wav")):
        with wave.open(str(path)) as file:
            clips.append(array("h", file.readframes(file.getnframes())))
    for name, kind in (("loudness", Loudness), ("voice", Voice)):
        random.seed(1)
        audio.DETECTOR = kind
        print(f"\n{name}\n{'':28}{'right':>8}{'answered after':>17}")
        took = heard = 0.0
        for noise in (hum, hiss, typing, tune):
            for below in (20, 10, 5):
                right, late = 0, []
                for clip in clips:
                    for loud in (2000, 300):
                        pcm, over = mix(clip, noise(len(clip) + 2 * ROOM * RATE), loud, below)
                        began = time.perf_counter()
                        events = listen(Ear(RATE, PAUSE), pcm)
                        took, heard = took + time.perf_counter() - began, heard + len(pcm) / 2 / RATE
                        if [e[0] for e in events] == ["started", "stopped"] and over - 0.6 < events[1][
                            1
                        ] < over + 1.2:
                            right += 1
                            late.append(events[1][1] - over)
                after = f"{sum(late) / len(late):.2f} s" if late else "-"
                print(f"{noise.__name__ + f', {below} dB below':28}{right:>4} of {2 * len(clips)}{after:>15}")
        for noise in (hum, hiss, typing, tune):
            wrong = 0
            for loud in (100, 300, 1000, 3000):
                samples = noise(10 * RATE)
                gain = loud / level(samples)
                pcm = array("h", (int(max(-32768, min(32767, s * gain))) for s in samples)).tobytes()
                wrong += bool(listen(Ear(RATE, PAUSE), pcm))
            print(f"{noise.__name__ + ' alone':28}taken for speech {wrong} times of 4")
        print(f"computing: {1000 * took / heard:.1f} ms for each second of sound")


if __name__ == "__main__":
    main()
