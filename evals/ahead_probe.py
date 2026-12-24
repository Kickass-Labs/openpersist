"""Does a model server start its answer sooner when it was given the new picture before the question?

    python evals/ahead_probe.py http://127.0.0.1:8106 --kind llama.cpp
    python evals/ahead_probe.py http://127.0.0.1:8106 --kind vllm --model qwen

Asks the model server itself, without our service, with prompts built like the service's: every round has a new picture,
"Press the button.", a call and its result, and older pictures turn into words. Ways, each with the same pictures:

- now:       picture and question together, as the service does today
- loaded:    the picture was sent on its own first, and has been read when the question comes
- exact:     the same, but ending right behind the picture (llama.cpp only)
- waiting:   the question comes while the picture is still being read, and waits for that
- stale:     an older picture is being read, is broken off, and the question comes with a newer one
"""

import argparse
import asyncio
import base64
import json
import random
import re
import statistics
import time

import httpx
from speed import COLOURS, picture

PRESS = {
    "type": "function",
    "function": {
        "name": "press",
        "description": "Presses the button of this colour: red, green, blue or yellow.",
        "parameters": {
            "type": "object",
            "properties": {"colour": {"type": "string"}},
            "required": ["colour"],
        },
    },
}
LOOK = {
    "type": "function",
    "function": {
        "name": "keep_watching",
        "description": "Do and say nothing for now, and look again when the screen changes.",
        "parameters": {"type": "object", "properties": {}},
    },
}
ABOUT = "You look at a screen with one button. When asked to press it, call press with its colour."
OLD = {"type": "text", "text": "(An older frame of the screen.)"}
WORDS = {"type": "text", "text": "Press the button."}


def shown(png: bytes) -> dict:
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{base64.b64encode(png).decode()}"},
    }


class Asker:
    def __init__(self, url: str, kind: str, model: str):
        self.http = httpx.AsyncClient(base_url=url, timeout=300)
        self.llama, self.model = kind == "llama.cpp", model
        self.marker = "<__media__>"

    async def begin(self) -> None:
        if self.llama:
            self.marker = (await self.http.get("/props")).json().get("media_marker") or self.marker

    def body(self, messages: list[dict]) -> dict:
        return {
            "model": self.model,
            "messages": messages,
            "tools": [PRESS, LOOK],
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }

    async def load(self, messages: list[dict]) -> float:
        """Has the prompt read, and nothing answered."""
        started = time.perf_counter()
        r = await self.http.post(
            "/v1/chat/completions", json=self.body(messages) | {"max_tokens": 0 if self.llama else 1}
        )
        r.raise_for_status()
        return time.perf_counter() - started

    async def load_exactly(self, messages: list[dict]) -> float:
        started = time.perf_counter()
        r = await self.http.post("/apply-template", json=self.body(messages))
        r.raise_for_status()
        prompt = r.json()["prompt"]
        *_, last = re.finditer(r"<__media_\w+__>", prompt)
        prompt = re.sub(r"<__media_\w+__>", self.marker, prompt[: last.end()])
        pictures = [
            part["image_url"]["url"].partition(",")[2]
            for m in messages
            if isinstance(m["content"], list)
            for part in m["content"]
            if part["type"] == "image_url"
        ]
        r = await self.http.post(
            "/completion",
            json={
                "prompt": {"prompt_string": prompt, "multimodal_data": pictures},
                "n_predict": 0,
                "cache_prompt": True,
            },
        )
        r.raise_for_status()
        return time.perf_counter() - started

    async def ask(self, messages: list[dict]) -> dict:
        """The seconds until the call begins, the call, and what the server says about the prompt."""
        started = time.perf_counter()
        begins, name, arguments, text, used, timings = None, "", "", "", {}, {}
        body = self.body(messages) | {
            "max_tokens": 60,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        async with self.http.stream("POST", "/v1/chat/completions", json=body) as r:
            if r.is_error:
                raise RuntimeError((await r.aread()).decode()[:500])
            async for line in r.aiter_lines():
                if not line.startswith("data: {"):
                    continue
                event = json.loads(line[6:])
                used, timings = event.get("usage") or used, event.get("timings") or timings
                for choice in event.get("choices") or ():
                    delta = choice["delta"]
                    text += delta.get("content") or ""
                    for call in delta.get("tool_calls") or ():
                        begins = begins or time.perf_counter() - started
                        name += call["function"].get("name") or ""
                        arguments += call["function"].get("arguments") or ""
        cached = (used.get("prompt_tokens_details") or {}).get("cached_tokens")
        return {
            "begins": begins,
            "whole": time.perf_counter() - started,
            "call": f"{name}({arguments})" if name else text[:60],
            "prompt": used.get("prompt_tokens"),
            "cached": cached if cached is not None else timings.get("cache_n"),
            "read_ms": timings.get("prompt_ms"),
        }


async def broken_off(task: asyncio.Task) -> None:
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def play(asker: Asker, way: str, rounds: int, seed: int, gap: float) -> list[dict]:
    """One session. Pictures that the last two calls were based on stay, as in the service."""
    dice = random.getstate()
    random.seed(seed)
    screens = [(c, picture(c)) for c in random.choices(list(COLOURS), k=2 * rounds)]
    random.setstate(dice)
    history, rows = [], []
    for i in range(rounds):
        colour, png = screens[2 * i]
        for message in [m for m in history if m["role"] == "user"]:
            message["content"] = [OLD if p["type"] == "image_url" else p for p in message["content"]]
        before = [{"role": "system", "content": ABOUT}, *history]
        turn = {"role": "user", "content": [shown(png), WORDS]}
        ahead = [*before, {"role": "user", "content": [shown(png)]}]
        took = None
        if way == "loaded":
            took = await asker.load(ahead)
        elif way == "exact":
            took = await asker.load_exactly(ahead)
        elif way == "waiting":
            loading = asyncio.create_task(asker.load(ahead))
            await asyncio.sleep(gap)
            started = time.perf_counter()
            await loading
            took = time.perf_counter() - started
        elif way == "stale":
            older = [*before, {"role": "user", "content": [shown(screens[2 * i + 1][1])]}]
            loading = asyncio.create_task(asker.load(older))
            await asyncio.sleep(gap)
            await broken_off(loading)
        row = await asker.ask([*before, turn])
        if way == "waiting" and row["begins"]:
            row["begins"] += took
            row["whole"] += took
        rows.append(row | {"loading": took, "right": f'"{colour}"' in row["call"].replace("\\", "")})
        call = {"name": "press", "arguments": json.dumps({"colour": colour})}
        history += [
            turn,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"call_{i}", "type": "function", "function": call}],
            },
            {"role": "tool", "tool_call_id": f"call_{i}", "content": "pressed"},
        ]
        await asyncio.sleep(0.1)
    return rows


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("--kind", choices=["llama.cpp", "vllm"], default="llama.cpp")
    p.add_argument("--model", default="model")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--repeat", type=int, default=2, help="sessions per way, each with other pictures")
    p.add_argument("--gap", type=float, default=0.05, help="seconds the loading has run in waiting and stale")
    p.add_argument("--ways", default="now,loaded,exact,waiting,stale")
    a = p.parse_args()
    asker = Asker(a.url, a.kind, a.model)
    await asker.begin()
    ways = [w for w in a.ways.split(",") if asker.llama or w != "exact"]
    await play(asker, "now", 2, 99, a.gap)  # warm up
    rows = {way: [] for way in ways}
    for n in range(a.repeat):
        for way in ways if n % 2 == 0 else ways[::-1]:
            rows[way] += await play(asker, way, a.rounds, n, a.gap)
    for way in ways:
        result = {"way": way}
        for what in ("begins", "whole", "loading", "prompt", "cached", "read_ms"):
            got = [row[what] for row in rows[way] if row[what] is not None]
            if got:
                result[what] = [round(f(got), 3) for f in (min, statistics.median, max)]
        result["right"] = f"{sum(row['right'] for row in rows[way])} of {len(rows[way])}"
        result["as_now"] = sum(x["call"] == y["call"] for x, y in zip(rows[way], rows[ways[0]], strict=True))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
