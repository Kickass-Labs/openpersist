"""How well and how fast is speech written down, whole and while it is still going on?

    python evals/writing.py LibriSpeech/dev-clean --folder sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8
    python evals/writing.py LibriSpeech/dev-clean --url http://127.0.0.1:9000

The first is a speech model inside this service (words.py), the second a model that hears, behind llama.cpp. Uses real
recordings from LibriSpeech (https://www.openslr.org/12), one from each speaker in turn, of 2 to 12 seconds. It needs
`pip install soundfile`. It counts wrong words, and for the first 1, 2 and 3 seconds of each recording also how many of the words that come out are what
was said there. "ready" is the time from the last sound until the words are there.
"""

import argparse
import asyncio
import json
import re
import statistics
import time
from itertools import chain, zip_longest
from pathlib import Path

import numpy
import soundfile

from openpersist.server.audio import wav
from openpersist.server.conversation import _recording
from openpersist.server.engine import LlamaCpp
from openpersist.server.words import Words

RATE = 16_000


def recordings(folder: Path, count: int) -> list[tuple[bytes, list[str]]]:
    found = []
    for speaker in sorted(folder.iterdir()):
        mine = []
        for page in sorted(speaker.rglob("*.trans.txt")):
            for line in page.read_text().splitlines():
                name, text = line.split(" ", 1)
                if 2 <= soundfile.info(page.parent / f"{name}.flac").duration <= 12:
                    mine.append((page.parent / f"{name}.flac", words(text)))
        found.append(mine)
    chosen = [one for one in chain.from_iterable(zip_longest(*found)) if one][:count]
    return [(numpy.int16(soundfile.read(file)[0] * 32767).tobytes(), said) for file, said in chosen]


def words(text: str) -> list[str]:
    return re.sub(r"[^\w' ]", " ", text.lower()).split()


def wrong(said: list[str], got: list[str], *, cut: bool = False) -> int:
    """Words to change, add or leave out. With `cut`, what was said may go on after what was heard."""
    row = list(range(len(said) + 1))
    for i, word in enumerate(got, 1):
        before, row = row, [i]
        for j, other in enumerate(said, 1):
            row.append(min(before[j] + 1, row[-1] + 1, before[j - 1] + (word != other)))
    return min(row) if cut else row[-1]


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("speech", type=Path)
    p.add_argument("--folder", default="", help="of a streaming model for sherpa-onnx")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument(
        "--at-once", type=int, default=1, help="pieces of sound that the speech model takes at once"
    )
    p.add_argument("--language", default="", help='such as "en"; without it, the model finds out')
    p.add_argument(
        "--talkers", default="", help="numbers of people who speak at the same time, such as 1,4,8"
    )
    p.add_argument("--url", default="", help="of llama.cpp with a model that hears")
    p.add_argument("--count", type=int, default=60)
    a = p.parse_args()
    writer = (
        LlamaCpp(a.url, "model")
        if a.url
        else Words("", "words", folder=a.folder, threads=a.threads, at_once=a.at_once)
    )
    chosen = recordings(a.speech, a.count)

    async def write(pcm: bytes) -> tuple[list[str], float]:
        """In real pieces of 100 ms, but without waiting for them."""
        if a.url:
            began = time.perf_counter()
            text = await writer.write_down([_recording(wav(pcm, RATE))])
        else:
            following = writer.follow(RATE, language=a.language)
            for i in range(0, len(pcm), RATE // 5):
                following.hear(pcm[i : i + RATE // 5])
                await following.now()
            began = time.perf_counter()
            following.end(0.5)  # the pause that ends speech is silence already
            text = await following.now()
        return words(text), time.perf_counter() - began

    await write(chosen[0][0])
    errors = spoken = 0
    ready, busy, seconds = [], time.perf_counter(), sum(len(pcm) / 2 / RATE for pcm, _ in chosen)
    for pcm, said in chosen:
        got, took = await write(pcm if a.url else pcm + bytes(RATE))
        errors, spoken = errors + wrong(said, got), spoken + len(said)
        ready.append(took)
    result = {"recordings": len(chosen), "wrong_words": f"{errors / spoken:.1%}"}
    result["ready"] = [round(t, 3) for t in (statistics.median(ready), max(ready))]
    result["work_per_second_of_speech"] = round((time.perf_counter() - busy) / seconds, 3)
    for cut in (1, 2, 3):
        errors = count = empty = 0
        for pcm, said in chosen:
            got, _ = await write(pcm[: cut * RATE * 2])
            errors, count, empty = errors + wrong(said, got, cut=True), count + len(got), empty + (not got)
        result[f"first_{cut}_s"] = {"wrong_words": f"{errors / max(1, count):.1%}", "nothing_heard": empty}
    print(json.dumps(result))
    for talkers in map(int, filter(None, a.talkers.split(","))):
        late = await asyncio.gather(
            *(talk(writer, [pcm for pcm, _ in chosen[n::talkers]][:6], a.language, n) for n in range(talkers))
        )
        late = sorted(chain.from_iterable(late))
        print(
            json.dumps({"talkers": talkers, "ready": [round(statistics.median(late), 3), round(late[-1], 3)]})
        )


async def talk(writer: Words, recordings: list[bytes], language: str, number: int) -> list[float]:
    """Speaks at the speed of a person. Gives how long the words took after each recording."""
    late, piece = [], RATE // 5
    await asyncio.sleep(number * 0.137)  # so that they don't all speak in step
    for pcm in recordings:
        following, began = writer.follow(RATE, language=language), time.perf_counter()
        pcm += bytes(RATE)  # half a second of silence, as the service hears it before speech is over
        for i in range(0, len(pcm), piece):
            await asyncio.sleep(max(0, began + (i + piece) / 2 / RATE - time.perf_counter()))
            following.hear(pcm[i : i + piece])
        end = time.perf_counter()
        following.end(0.5)
        await following.now()
        late.append(time.perf_counter() - end)
    return late


if __name__ == "__main__":
    asyncio.run(main())
