"""The scenes of run.py for a model by itself: it gets the screen, answers, and gets the next one. No openpersist.

    python alone.py --standin right --paused --many 14 --out check.json        # checks this file; also: idle, eager
    python alone.py http://127.0.0.1:8080 --model gemma-4-12b --paused --out paused.json
    python alone.py http://127.0.0.1:8080 --model gemma-4-12b --speed 2 --out twice.json

This is the plainest loop there is, on purpose, so that a score is the model's own. It works with any server that takes
OpenAI's chat format. With `--paused` the scene stands still while the model answers, which shows what it can do at all.

The words can come in three ways, and only runs with the same way can be compared:

    typed    as text, at once
    spoken   as text, once they would have been spoken; with `--heard`, what a speech model made of them
    sound    as the recording itself, once it has been spoken, for a model that hears
"""

import argparse
import asyncio
import base64
import io
import json
import os
import re
import time
import wave
from pathlib import Path

import httpx
from playwright.async_api import async_playwright
from run import ABOUT, HEIGHT, LOOKS, WIDTH, Clock, Run, broken, next_step, summary, write
from scenes import scenes
from stream import RATE, Silence, Voice

from openpersist.server.engine import Thoughts

STEP = 0.5  # seconds that a paused scene goes on after each answer
PATIENCE = 60  # seconds that an answer may take before the scene counts as broken


def tools(size: tuple[int, int]) -> list[dict]:
    def number(name: str, most: int) -> dict:
        return {"type": "number", "description": f"{name}, from 0 to {most}"}

    place = {"x": number("From left to right", size[0]), "y": number("From top to bottom", size[1])}
    click = {"type": "object", "properties": place, "required": ["x", "y"]}
    made = [
        ("click", "Clicks at a point of the screen.", click),
        (
            "wait",
            "Does nothing for now. The next screen comes right after.",
            {"type": "object", "properties": {}},
        ),
    ]
    return [
        {"type": "function", "function": {"name": name, "description": about, "parameters": takes}}
        for name, about, takes in made
    ]


def spoken(text: str) -> str:
    """What the user would hear: not the thoughts, nor their markers. Gemma 4 can write empty ones when it has nothing to say."""
    thoughts = Thoughts()
    return (thoughts.without(text) + thoughts.rest()).strip()


def whole(arguments: str) -> str:
    """What of a call goes back into the conversation. Servers refuse one that isn't JSON, and with it all that follows."""
    try:
        return arguments if isinstance(json.loads(arguments), dict) else "{}"
    except ValueError:
        return "{}"


class Chat:
    """A model behind OpenAI's chat format."""

    def __init__(self, url: str, model: str, key: str, more: dict, tokens: int):
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.http = httpx.AsyncClient(base_url=url.removesuffix("/v1"), headers=headers, timeout=PATIENCE)
        self.body = {"model": model, "temperature": 0, "max_tokens": tokens} | more

    async def ask(self, run: "AloneRun", messages: list[dict]) -> tuple[str, list[dict], dict]:
        body = self.body | {"messages": messages, "tools": tools(run.size)}
        r = await self.http.post("/v1/chat/completions", json=body)
        if r.is_error:
            raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
        answer = r.json()
        message = answer["choices"][0]["message"]
        calls = [call["function"] for call in message.get("tool_calls") or ()]
        return spoken(message.get("content") or ""), calls, answer.get("usage") or {}


class StandIn:
    """Knows the scene, so it shows what this file gets wrong."""

    def __init__(self, how: str, pace: float):
        self.how, self.pace = how, pace

    async def ask(self, run: "AloneRun", messages: list[dict]) -> tuple[str, list[dict], dict]:
        assert messages[-1]["role"] == "user" and messages[-1]["content"][-1]["type"] == "image_url"
        do = await next_step(self.how, run)
        await asyncio.sleep(self.pace)  # what it saw is old by now, as with a real model
        if isinstance(do, str):
            return do, [], {}
        if do is None:
            return "", [{"name": "wait", "arguments": "{}"}], {}
        x, y = (at / 1000 * side for at, side in zip(do, run.size, strict=True))
        return "", [{"name": "click", "arguments": json.dumps({"x": x, "y": y})}], {}


class AloneRun(Run):
    def __init__(self, scene, page, clock: Clock, model, words: str, voice, heard: dict, size, pictures: int):
        super().__init__(scene, page, clock)
        self.model, self.words, self.voice, self.heard = model, words, voice, heard
        self.size, self.pictures = size, pictures
        self.told: list[dict] = []  # the conversation, without the pictures
        self.shots: list[bytes] = []
        self.calls: list[dict] = []

    async def go(self) -> dict:
        await self.page.goto(Path(__file__).with_name("stage.html").as_uri())
        await self.page.evaluate("(spec) => stage.load(spec)", self.scene)
        self.told.append({"role": "user", "content": [self._given(self.scene["goal"])]})
        self.began = self.clock.time()
        if self.clock.paused:
            while not await self._is_over():
                await self._turn()
                await self._go_on(STEP)
        else:
            tasks = [asyncio.create_task(t) for t in (self._until_over(), self._act(), self._happen())]
            await asyncio.wait(tasks[:2], return_when=asyncio.FIRST_COMPLETED)
            for task in tasks:
                task.cancel()
            ended = await asyncio.gather(*tasks, return_exceptions=True)
            self.errors += [repr(e) for e in ended if isinstance(e, Exception)]
        return self.judge(await self._clicks()) | {"calls": self.calls}

    async def _go_on(self, seconds: float) -> None:
        """Moves a paused scene on, from one thing that happens to the next."""
        end = self.clock.time() + seconds
        while (due := await self._due()) and due[0][0] <= end:
            self.clock.to(due[0][0])
            await self._now(due[0][1], None)
        self.clock.to(end)

    async def _act(self) -> None:
        while True:
            started = time.time()
            if not await self._turn():
                await asyncio.sleep(max(0, started + LOOKS - time.time()))

    def _lasts(self, event: dict) -> float:
        return len(self.voice.say(event["say"])) / RATE if self.words != "typed" and "say" in event else 0

    async def _hear(self, words: str, live) -> float:
        self.told.append({"role": "user", "content": [self._given(words)]})
        return self.clock.time()

    def _given(self, words: str) -> dict:
        if self.words != "sound":
            return {"type": "text", "text": self.heard.get(words, words)}
        file = io.BytesIO()
        with wave.open(file, "wb") as sound:
            sound.setnchannels(1)
            sound.setsampwidth(2)
            sound.setframerate(RATE)
            sound.writeframes(self.voice.say(words).tobytes())
        data = base64.b64encode(file.getvalue()).decode()
        return {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}

    def _messages(self) -> list[dict]:
        """The conversation, and at its end the newest screens. The user's messages in a row become one."""
        shown = []
        for i, shot in enumerate(self.shots):
            name = "The screen now:" if i == len(self.shots) - 1 else "An earlier screen:"
            picture = {"url": f"data:image/jpeg;base64,{base64.b64encode(shot).decode()}"}
            shown += [{"type": "text", "text": name}, {"type": "image_url", "image_url": picture}]
        messages = [{"role": "system", "content": ABOUT}]
        for message in [*self.told, {"role": "user", "content": shown}]:
            if message["role"] == "user" == messages[-1]["role"]:
                messages[-1] = {"role": "user", "content": messages[-1]["content"] + message["content"]}
            else:
                messages.append(message)
        return messages

    async def _turn(self) -> bool:
        """One look and one answer. Returns whether the model clicked."""
        shot = await self.page.screenshot(type="jpeg", quality=80)
        self.shots = [*self.shots, shot][-self.pictures :]
        knew, asked = len(self.told), time.time()
        text, calls, used = await self.model.ask(self, self._messages())
        self.took.append(time.time() - asked)
        more = (used.get("prompt_tokens", 0), 0, used.get("completion_tokens", 0))
        self.used = [a + b for a, b in zip(self.used, more, strict=True)]
        if text:
            self.said.append({"at": self.clock.time(), "text": text})
        acts, results = [], []
        for call in calls:
            if call["name"] == "wait":
                continue
            id = f"call{len(self.calls):05}"
            came = await self._click(call)
            self.calls.append({"at": round(self.clock.time() - self.began, 2), **call, "came": came})
            acts.append(
                {"id": id, "type": "function", "function": call | {"arguments": whole(call["arguments"])}}
            )
            results.append({"role": "tool", "tool_call_id": id, "content": came})
        if text or acts:
            answer = {"role": "assistant", "content": text} | ({"tool_calls": acts} if acts else {})
            self.told[knew:knew] = [answer, *results]  # before what it could not know yet
        return bool(acts)

    async def _click(self, call: dict) -> str:
        try:
            given = json.loads(call["arguments"])
            x, y = (float(given[name]) / side for name, side in zip("xy", self.size, strict=True))
        except (ValueError, KeyError, TypeError) as e:
            return f"failed: {e!r}"
        if call["name"] != "click":
            return f"failed: there is no {call['name']}"
        await self.page.mouse.click(min(max(x, 0) * WIDTH, WIDTH - 1), min(max(y, 0) * HEIGHT, HEIGHT - 1))
        return "done"


async def play(chosen, make, at_once: int, until: float, keep, results: list[dict]) -> list[dict]:
    """Runs those scenes side by side that have no result yet. `make` gives the run of a scene on a page."""
    there = {r["id"] for r in results}
    waiting = [scene for scene in reversed(chosen) if scene["id"] not in there]
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()

        async def work():
            while waiting and time.time() < until:
                scene = waiting.pop()
                page = await browser.new_page(viewport={"width": WIDTH, "height": HEIGHT})
                run = make(scene, page)
                try:
                    done = await run.go()
                except Exception as e:  # noqa: BLE001
                    done = broken(scene, [repr(e)])
                await page.close()
                results.append(done)
                keep(results)
                how = "ok" if done["ok"] else f"MISS {done['wrong']} {done['errors']}"
                print(done["id"], done["kind"], how if done["asked"] else "left out", flush=True)

        await asyncio.gather(*(work() for _ in range(at_once)))
        await browser.close()
    return results


def so_far(out: Path, setup: dict) -> list[dict]:
    """The results of an earlier run into the same file, without the scenes that broke."""
    if not out.exists():
        return []
    earlier = json.loads(out.read_text())
    if {**earlier["setup"], "date": ""} != {**json.loads(json.dumps(setup)), "date": ""}:
        raise SystemExit(f"{out} is there already, with other settings")
    return [r for r in earlier["results"] if not r["errors"]]


def write_down(texts: list[str], voice, out: str) -> None:
    """What Whisper makes of each request, for `--heard`."""
    import numpy as np
    from faster_whisper import WhisperModel

    ears = WhisperModel("base.en", device="cpu", compute_type="int8")
    heard = {}
    for text in texts:
        sound = voice.say(text).astype(np.float32) / 32768
        heard[text] = "".join(s.text for s in ears.transcribe(sound, language="en")[0]).strip()
    Path(out).write_text(json.dumps(heard, indent=1))


def plain(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("url", nargs="?", help="of the model server; its key is in MODEL_KEY")
    p.add_argument("--model", default="model", help="what the model server calls it")
    p.add_argument("--name", help="what the results call it")
    p.add_argument(
        "--more", type=json.loads, default={}, help="JSON to add to each request, e.g. to turn thinking off"
    )
    p.add_argument("--tokens", type=int, default=300, help="that an answer may have")
    p.add_argument("--pictures", type=int, default=2, help="how many screens it sees at once")
    p.add_argument("--pixels", action="store_true", help="it gives places in pixels, not from 0 to 1000")
    p.add_argument("--paused", action="store_true", help="the scene waits for the model")
    p.add_argument("--speed", type=float, default=1)
    p.add_argument("--words", choices=["typed", "spoken", "sound"], default="typed")
    p.add_argument("--voice", type=Path, help="folder of a Piper voice")
    p.add_argument("--heard", type=Path, help="what a speech model heard; --write-down makes it")
    p.add_argument("--write-down", action="store_true", help="only write down what Whisper hears, into --out")
    p.add_argument("--standin", choices=["right", "idle", "eager"])
    p.add_argument("--pace", type=float, default=0.4, help="seconds that the stand-in takes for an answer")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--many", type=int, default=300)
    p.add_argument("--at-once", type=int, default=1, help="side by side, which slows most servers down")
    p.add_argument("--minutes", type=float, default=600, help="after which no new scene begins")
    p.add_argument(
        "--out", required=True, help="a run that was cut off goes on where it was, if this is there"
    )
    a = p.parse_args()
    if a.words == "sound" and not (a.voice or a.standin):
        p.error("--words sound needs --voice")
    chosen, voice = scenes(a.seed, a.many), Voice(a.voice) if a.voice else Silence()
    if a.write_down:
        texts = [t for s in chosen for t in [s["goal"], *(e["say"] for e in s["events"] if "say" in e)]]
        return write_down(texts, voice, a.out)
    heard = json.loads(a.heard.read_text()) if a.heard else {}
    size = (WIDTH, HEIGHT) if a.pixels else (1000, 1000)
    key = os.environ.get("MODEL_KEY", "")
    model = StandIn(a.standin, a.pace) if a.standin else Chat(a.url, a.model, key, a.more, a.tokens)
    setup = {"model": a.name or a.standin or a.model, "path": "alone", "words": a.words}
    setup |= {"world": "paused" if a.paused else "live", "speed": a.speed, "seed": a.seed, "many": a.many}
    setup |= {"pictures": a.pictures, "pixels": a.pixels, "more": a.more, "tokens": a.tokens}
    setup |= {"at_once": a.at_once, "date": time.strftime("%Y-%m-%d")}
    if heard:
        setup["misheard"] = sum(plain(text) != plain(got) for text, got in heard.items())

    def make(scene, page):
        clock = Clock(a.speed, a.paused)
        return AloneRun(scene, page, clock, model, a.words, voice, heard, size, a.pictures)

    until, results = time.time() + a.minutes * 60, so_far(Path(a.out), setup)
    summary(await play(chosen, make, a.at_once, until, lambda results: write(a.out, setup, results), results))


if __name__ == "__main__":
    asyncio.run(main())
