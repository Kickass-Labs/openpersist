"""Whether a graphics card takes longer for a look after a rest, whether a little work now and then prevents it, and what
that costs in power.

    python evals/resting.py http://127.0.0.1:8106          # llama.cpp, started with --parallel 2

The model looks at one new picture after another, with rests in between. In some rests, the server's second place gets one
token to read and one to write every so often. All rests come mixed, so that a warmer card doesn't favour any. NVIDIA's
own tool says ten times a second how fast the card's clocks run and how much power it takes, if there is one.
"""

import argparse
import base64
import io
import json
import random
import shutil
import statistics
import subprocess
import threading
import time
from collections import defaultdict

import httpx
from PIL import Image, ImageDraw, ImageFont

ASKED = "clocks.gr,clocks.mem,pstate,power.draw,utilization.gpu"


def picture(i: int) -> str:
    image = Image.new("RGB", (1280, 720), "#f6f6f6")
    draw = ImageDraw.Draw(image)
    for line in range(20):
        draw.text((40, 60 + 30 * line), f"line {line}: {i * 7919 + line}", "#333", ImageFont.load_default(18))
    out = io.BytesIO()
    image.save(out, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


class Card:
    """What nvidia-smi says, with the time at which it said it."""

    def __init__(self):
        self.seen: list[tuple[float, list[str]]] = []
        self._tool = None
        if tool := shutil.which("nvidia-smi"):
            command = [
                tool,
                f"--query-gpu={ASKED}",
                "--format=csv,noheader,nounits",
                "-lms",
                "100",
                "-i",
                "0",
            ]
            self._tool = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self._tool.stdout:
            self.seen.append((time.monotonic(), [value.strip() for value in line.split(",")]))

    def between(self, start: float, end: float) -> dict:
        seen = [values for when, values in self.seen if start <= when <= end]
        if not seen:
            return {}
        clock, memory, _, power, _ = zip(*seen, strict=True)
        return {
            "clock": statistics.median(map(float, clock)),
            "memory clock": statistics.median(map(float, memory)),
            "state": seen[-1][2],
            "watts": round(statistics.mean(map(float, power)), 1),
        }

    def stop(self) -> None:
        if self._tool:
            self._tool.terminate()


def look(http: httpx.Client, i: int) -> dict:
    content = [
        {"type": "image_url", "image_url": {"url": picture(i)}},
        {"type": "text", "text": "Is there a red button in the picture? Answer with one word."},
    ]
    body = {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 8,
        "temperature": 0,
        "id_slot": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    started = time.monotonic()
    answer = http.post("/v1/chat/completions", json=body).raise_for_status().json()
    timings = answer["timings"]
    return {
        "seconds": round(time.monotonic() - started, 4),
        "prompt": round(timings["prompt_ms"]),
        "tokens": timings["prompt_n"],
        "writing": round(timings["predicted_ms"]),
    }


def nudge(http: httpx.Client) -> float:
    started = time.monotonic()
    body = {"prompt": "a", "n_predict": 1, "id_slot": 1, "cache_prompt": False}
    http.post("/completion", json=body).raise_for_status()
    return time.monotonic() - started


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("--rests", default="1.5,2.5,5,10", help="seconds")
    p.add_argument("--nudges", default="0,1.5,1,0.5", help="seconds between them; 0 is none")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--quiet", type=float, default=30, help="seconds to measure the power of a rest for")
    a = p.parse_args()
    rests, nudges = ([float(n) for n in given.split(",")] for given in (a.rests, a.nudges))
    card, looks, took = Card(), defaultdict(list), []

    def rest(seconds: float, every: float) -> None:
        end = time.monotonic() + seconds
        while every and end - time.monotonic() > every:
            time.sleep(every)
            took.append(nudge(http))
        time.sleep(max(0, end - time.monotonic()))

    with httpx.Client(base_url=a.url, timeout=300, trust_env=False) as http:
        for i in range(3):
            look(http, i)
        plan = [(r, n) for r in rests for n in nudges if n < r] * a.rounds
        random.Random(1).shuffle(plan)
        for i, (seconds, every) in enumerate(plan):
            look(http, 1000 + 2 * i)  # so that each rest begins right after work
            rest(seconds, every)
            before = time.monotonic()
            result = look(http, 1001 + 2 * i) | card.between(before - 0.35, before)
            looks[seconds, every].append(result)
            print(json.dumps({"rest": seconds, "nudge every": every} | result), flush=True)
        for every in nudges:
            look(http, 9000)
            began = time.monotonic()
            rest(a.quiet, every)
            power = card.between(began + min(5, a.quiet / 2), time.monotonic())
            print(json.dumps({"power of a rest": a.quiet, "nudge every": every} | power), flush=True)
    card.stop()
    print(f"\n{'rest':>5} {'nudge':>6} {'look, s':>8} {'most, s':>8} {'reading, ms':>12}  clock before")
    for (seconds, every), results in sorted(looks.items()):
        times = [r["seconds"] for r in results]
        clocks = [r["clock"] for r in results if "clock" in r]
        print(
            f"{seconds:5} {every or 'none':>6} {statistics.median(times):8.3f} {max(times):8.3f}"
            f" {statistics.median(r['prompt'] for r in results):12.0f}  {statistics.median(clocks) if clocks else '?'}"
        )
    if took:
        print(f"a nudge takes {statistics.median(took):.3f} s, at most {max(took):.3f} s")


if __name__ == "__main__":
    main()
