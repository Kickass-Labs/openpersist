"""How long after the last sound of a request the model is asked, and its answer is there.

    python evals/pause.py --speech-model FOLDER            # of a streaming model for sherpa-onnx
    python evals/pause.py --speech-model FOLDER --ahead    # as on a graphics card of one's own

Needs no GPU: the model is a stand-in that takes a quarter of a second. The recordings are played as fast as they were
spoken, with silence behind them. Half a second of that is the pause that ends a request.
"""

import argparse
import asyncio
import statistics
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

import openpersist
from openpersist.server.app import Service
from openpersist.server.engine import ModelServer
from openpersist.server.store import FileStore
from openpersist.server.words import Words

TAKES = 0.25  # seconds
LOUD = 500  # of 32768: quieter than that is no speech


class StandIn(ModelServer):
    model = "stand-in"

    def __init__(self):
        self.asked = []

    async def stream(self, messages, tools, customer="", session="", **options):
        self.asked.append(time.perf_counter())
        await asyncio.sleep(TAKES)
        yield "Done."

    async def read_ahead(self, messages, tools, customer="", session=""):
        pass


async def ask(server: str, engine: StandIn, file: Path) -> dict[str, float]:
    """Seconds after the last sound."""
    with wave.open(str(file)) as wav:
        rate, pcm = wav.getframerate(), wav.readframes(wav.getnframes())
    last = np.nonzero(abs(np.frombuffer(pcm, np.int16).astype(int)) > LOUD)[0][-1] / rate
    times, over = {}, asyncio.Event()
    async with openpersist.connect("stand-in", server=server, rate=rate) as live:

        async def read() -> None:
            async for event in live:
                times.setdefault(event["type"], time.perf_counter())
                if event["type"] == "response.done":
                    over.set()

        reading = asyncio.create_task(read())
        sound, step, began = pcm + bytes(rate * 4), rate // 50 * 2, time.perf_counter()
        for at in range(0, len(sound), step):
            await asyncio.sleep(max(0, began + at / 2 / rate + 0.02 - time.perf_counter()))
            await live.hear(sound[at : at + step])
            if over.is_set():
                break
        await asyncio.wait_for(over.wait(), 10)
        reading.cancel()
    names = {
        "the pause is over": "input_audio_buffer.speech_stopped",
        "its words are there": "conversation.item.input_audio_transcription.completed",
        "the answer is there": "response.done",
    }
    end = began + last
    return {what: times[name] - end for what, name in names.items()} | {
        "the model is asked": engine.asked[-1] - end
    }


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--speech-model", required=True)
    p.add_argument("--ahead", action="store_true")
    p.add_argument("--rounds", type=int, default=3)
    a = p.parse_args()
    engine = StandIn()
    engine.ahead, engine.ears = a.ahead, Words("", "ears", folder=a.speech_model)
    with tempfile.TemporaryDirectory() as folder:
        store = FileStore(Path(folder) / "sessions.db")
        await store.open()
        async with Service([engine], store).serve("127.0.0.1", 0) as server:
            address = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            files = sorted((Path(__file__).parent / "speech").glob("*.wav"))
            took = [await ask(address, engine, file) for _ in range(a.rounds) for file in files]
        await store.close()
    for what in took[0]:
        values = [one[what] * 1000 for one in took]
        print(f"{what}: median {statistics.median(values):.0f} ms, slowest {max(values):.0f} ms")


if __name__ == "__main__":
    asyncio.run(main())
