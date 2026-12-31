"""The scenes of run.py for a model that takes one open stream: a second of sound and one picture, every second.

    python stream.py --standin right --many 14 --out check.json    # checks this file, without a model; also: idle
    python stream.py ws://127.0.0.1:8099 --model /path/to/MiniCPM-o-5_5 --out a.json

It speaks vLLM-Omni's protocol for MiniCPM-o 5.5 and doesn't go through openpersist, which holds no such stream. Requests
are spoken, and a scene's clock starts when the words end. With `--aims`, a click is held back where the screen has
changed, as `openpersist.aims` does it; the run of 2026-12-30 had that.
"""

import argparse
import asyncio
import base64
import io
import json
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import websockets
from PIL import Image
from playwright.async_api import async_playwright
from run import ABOUT, HEIGHT, WIDTH, Run, broken, next_step, summary, write
from scenes import scenes

from openpersist.client.devices import differs

RATE = 16_000
RULES = (
    "You are operating in duplex Agent mode. The timeline is organized into units of approximately one second. In the"
    " user_video_slot, you receive one frame of the user's screen for the current unit. In the user_audio_slot, you"
    " receive the user's speech for the current unit. When you need to speak, make a speak decision in the"
    " ai_spoken_slot; otherwise, make a listen decision. You may generate think or tool_call content in the"
    " ai_non_spoken_slot. If no additional action is needed, make a no_action decision. In the input_event_slot, you"
    " receive tool results.\n\n"
)
CHANGED = "not done: the screen changed at that place before it could happen. Look at it again"
MOST_HELD_BACK = 2
# The server makes a 1280x720 picture 616x336. With vllm_omni.patch it leaves sizes that are multiples of 56 as they are.
BIG = (952, 560)


def bigger(picture: bytes) -> bytes:
    out = io.BytesIO()
    Image.open(io.BytesIO(picture)).convert("RGB").resize(BIG, Image.Resampling.LANCZOS).save(
        out, "JPEG", quality=92
    )
    return out.getvalue()


def click_tool(size: tuple[int, int]) -> dict:
    """Takes both numbers in one field: asked for x and y, the model wrote both into x in every one of 130 refused calls."""
    where = (
        f'Two numbers, "x, y". x goes from 0 at the left edge of the screen to {size[0]} at the right edge, y from 0'
        f" at the top edge to {size[1]} at the bottom edge."
    )
    return {
        "type": "function",
        "name": "click",
        "description": "Clicks at a point of the screen.",
        "parameters": {
            "type": "object",
            "properties": {"place": {"type": "string", "description": where}},
            "required": ["place"],
        },
    }


class Voice:
    """Speaks with a Piper voice, and keeps what it has spoken."""

    def __init__(self, folder: Path):
        from piper import PiperVoice

        self.maker, self.made = PiperVoice.load(next(folder.glob("*.onnx"))), {}
        self.kept = folder / "made.npz"
        if self.kept.exists():
            with np.load(self.kept) as made:
                self.made = dict(
                    zip(made["texts"].tolist(), np.split(made["sound"], made["ends"]), strict=False)
                )

    def keep(self) -> None:
        """Writes down everything it has spoken, for the next time."""
        texts, sounds = list(self.made), list(self.made.values())
        ends = np.cumsum([len(sound) for sound in sounds])
        np.savez(self.kept, texts=np.array(texts), sound=np.concatenate(sounds), ends=ends)

    def say(self, text: str) -> np.ndarray:
        if text not in self.made:
            chunks = list(self.maker.synthesize(text))
            sound = np.concatenate([c.audio_float_array for c in chunks])
            loud = np.flatnonzero(np.abs(sound) > 0.01)
            sound = sound[loud[0] : loud[-1] + 1]
            at = np.arange(0, len(sound) - 1, chunks[0].sample_rate / RATE)
            sound = np.interp(at, np.arange(len(sound)), sound)
            self.made[text] = (sound / np.abs(sound).max() * 0.7 * 32767).astype("<i2")
        return self.made[text]


class Silence:
    """In place of the voice when no model listens."""

    def say(self, text: str) -> np.ndarray:
        return np.full(int(RATE * 0.06 * len(text)), 100, "<i2")


class Microphone:
    def __init__(self):
        self.sound, self.started = np.zeros(RATE * 240, "<i2"), time.time()

    def speak(self, sound: np.ndarray) -> float:
        """Puts words in from now on. Returns when they end."""
        at = int((time.time() - self.started) * RATE)
        end = min(at + len(sound), len(self.sound))
        self.sound[at:end] = sound[: end - at]
        return self.started + end / RATE

    def second(self, i: int) -> bytes:
        return self.sound[i * RATE : (i + 1) * RATE].tobytes().ljust(RATE * 2, b"\0")


class StreamRun(Run):
    def __init__(
        self, scene, page, voice, model: str, size: tuple[int, int], big: bool = False, aims: bool = False
    ):
        super().__init__(scene, page)
        self.aims = aims
        self.voice, self.model, self.size, self.big = voice, model, size, big
        self.leaving = False
        self.began = float("inf")
        self.held_back, self.calls, self.lag = 0, [], 0.0
        self.decided = Counter()
        self.frame, self.settled = b"", asyncio.Event()
        self.speaking = False

    async def go(self, server: str) -> dict:
        page = self.page
        await page.goto(Path(__file__).with_name("stage.html").as_uri())
        await page.evaluate("(spec) => stage.load(spec)", self.scene)
        goal = await asyncio.to_thread(self.voice.say, self.scene["goal"])
        for event in self.scene["events"]:
            if "say" in event:
                await asyncio.to_thread(self.voice.say, event["say"])
        address = f"{server}/v1/realtime?" + urlencode({"duplex": "1", "model": self.model, "autostart": "0"})
        async with websockets.connect(address, max_size=1 << 26, open_timeout=120) as socket:
            await socket.send(json.dumps({"type": "session.update", "session": self._session()}))
            async with asyncio.timeout(120):
                while (first := json.loads(await socket.recv()))["type"] != "session.created":
                    if first["type"] == "error":
                        raise RuntimeError(json.dumps(first)[:500])
            self.microphone = Microphone()
            self.began = self.microphone.speak(goal)
            tasks = [
                asyncio.create_task(t) for t in (self._listen(socket), self._feed(socket), self._happen(None))
            ]
            try:
                over = asyncio.create_task(self._until_over())
                await asyncio.wait([over, *tasks[:2]], return_when=asyncio.FIRST_COMPLETED)
                over.cancel()
                self.leaving = True
                await socket.send(json.dumps({"type": "session.close"}))
                await asyncio.sleep(0.2)
            except websockets.ConnectionClosed as e:
                if not self.leaving:
                    self.errors.append(repr(e))
            finally:
                for task in tasks:
                    task.cancel()
                ended = await asyncio.gather(*tasks, return_exceptions=True)
        self.errors += [
            repr(e)
            for e in ended
            if isinstance(e, Exception) and not (self.leaving and isinstance(e, websockets.ConnectionClosed))
        ]
        return self.judge(await self._clicks()) | {
            "calls": self.calls,
            "lag": round(self.lag, 2),
            "decided": dict(self.decided),
        }

    def _session(self) -> dict:
        extra = {
            "auto_response": True,
            "force_listen_count": 0,
            "clock": "input",
            "silence_continuation": False,
            "realtime_tools": [click_tool(self.size)],
        }
        return {
            "model": self.model,
            "modalities": ["text"],
            "instructions": RULES + ABOUT,
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "sample_rate_hz": RATE,
            "audio": {"input": {"sample_rate_hz": RATE}, "output": {"sample_rate_hz": 24_000}},
            "turn_detection": None,
            "overlap_policy": "listen_only",
            "playback_commit_policy": "ack_only",
            "extra_body": extra,
        }

    async def _feed(self, socket) -> None:
        """Each second, the sound of the last one and the screen as it is now. It waits for the model, never skips sound."""
        i = 0
        while True:
            due = self.microphone.started + i + 1
            await asyncio.sleep(max(0, due - time.time()))
            self.frame = await self.page.screenshot(type="jpeg", quality=90)
            self.lag = max(self.lag, time.time() - due)
            picture = await asyncio.to_thread(bigger, self.frame) if self.big else self.frame
            self.settled.clear()
            sent = time.time()
            message = {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(self.microphone.second(i)).decode(),
                "format": "pcm16",
                "sample_rate_hz": RATE,
                "duration_ms": 1000,
                "audio_end_ms": (i + 1) * 1000,
                "video_frames": [base64.b64encode(picture).decode()],
            }
            await socket.send(json.dumps(message))
            await asyncio.wait_for(self.settled.wait(), 60)
            self.took.append(time.time() - sent)
            i += 1

    async def _listen(self, socket) -> None:
        async for raw in socket:
            event = json.loads(raw)
            match event["type"]:
                case "input_audio_buffer.processed":
                    decisions = [u["decision"] for u in event.get("units", ())]
                    self.decided.update(decisions)
                    if "decision" in event:
                        self.errors.append(json.dumps(event)[:300])
                    if "listen" in decisions:
                        self.speaking = False
                    self.settled.set()
                case "response.text.delta" | "response.output_text.delta" if event["delta"].strip():
                    if not self.speaking:
                        self.said.append({"at": time.time(), "text": ""})
                        self.speaking = True
                    self.said[-1]["text"] += event["delta"]
                case "response.output_item.done" if event["item"]["type"] == "function_call":
                    await self._call(socket, event["item"])
                case "duplex.function_call.done" | "duplex.function_call.suppressed":
                    self.calls.append(
                        {"at": round(time.time() - self.began, 2), "odd": json.dumps(event)[:400]}
                    )
                case "error" if "tool call" in str(
                    event.get("error")
                ):  # the model's own mistake, not a broken run
                    self.calls.append(
                        {"at": round(time.time() - self.began, 2), "refused": str(event["error"])}
                    )
                case "error":
                    self.errors.append(json.dumps(event.get("error", event))[:400])
                case "session.closed" | "session.expired":
                    return

    async def _call(self, socket, item: dict) -> None:
        note = {"at": round(time.time() - self.began, 2), "arguments": item["arguments"]}
        self.calls.append(note)
        try:
            x, y = map(float, re.findall(r"\d+(?:\.\d+)?", json.loads(item["arguments"])["place"]))
            x, y = x / self.size[0], y / self.size[1]
        except (ValueError, KeyError, TypeError) as e:
            output = f"failed: {e!r}"
        else:
            now = await self.page.screenshot(type="jpeg", quality=90)
            changed = (
                self.aims
                and self.held_back < MOST_HELD_BACK
                and await asyncio.to_thread(differs, self.frame, now, x, y)
            )
            self.held_back = self.held_back + 1 if changed else 0
            if changed:
                output = CHANGED
            else:
                await self.page.mouse.click(
                    min(max(x, 0) * WIDTH, WIDTH - 1), min(max(y, 0) * HEIGHT, HEIGHT - 1)
                )
                output = "done"
        note["came"] = output
        answer = {"type": "function_call_output", "call_id": item["call_id"], "output": output}
        await socket.send(json.dumps({"type": "conversation.item.create", "item": answer}))

    async def _hear(self, words: str, live) -> float:
        out = self.microphone.speak(self.voice.say(words))
        await asyncio.sleep(max(0, out - time.time()))
        return out


class StandIn:
    """A server that knows the scene and does what is right, or nothing."""

    def __init__(self, how: str):
        self.how, self.runs, self.asked = how, [], 0

    async def __call__(self, socket) -> None:
        run, busy = None, {}
        async for raw in socket:
            event = json.loads(raw)
            if event["type"] == "session.update":
                await socket.send(json.dumps({"type": "session.created", "session": {}}))
                run = next(r for r in self.runs if r.model == event["session"]["model"])
            elif event["type"] == "conversation.item.create":
                busy.pop(event["item"]["call_id"])
            elif event["type"] == "input_audio_buffer.append":
                assert len(base64.b64decode(event["audio"])) == RATE * 2 and event["video_frames"]
                await asyncio.sleep(0.3)
                said = await self._next(socket, run, busy) if self.how == "right" and not busy else False
                units = [{"end_ms": event["audio_end_ms"], "decision": "speak" if said else "listen"}]
                await socket.send(json.dumps({"type": "input_audio_buffer.processed", "units": units}))
            elif event["type"] == "session.close":
                await socket.send(json.dumps({"type": "session.closed"}))

    async def _next(self, socket, run, busy) -> bool:
        if time.time() < run.began:
            return False
        do = await next_step("right", run)
        if isinstance(do, str):
            await socket.send(json.dumps({"type": "response.output_text.delta", "delta": do}))
            return True
        if do:
            x, y = (at / 1000 for at in do)
            self.asked += 1
            busy[id := f"call{self.asked}"] = do
            arguments = json.dumps({"place": f"{round(x * run.size[0])}, {round(y * run.size[1])}"})
            item = {"type": "function_call", "call_id": id, "name": "click", "arguments": arguments}
            await socket.send(json.dumps({"type": "response.output_item.done", "item": item}))
        return False


async def play(
    chosen, server, model, voice, size, at_once, until, keep, big=False, standin=None, aims=False
) -> list[dict]:
    """Runs scenes side by side. `keep` is called with the results so far after each one."""
    waiting, results = chosen[::-1], []
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()

        async def work():
            while waiting and time.time() < until:
                scene = waiting.pop()
                page = await browser.new_page(viewport={"width": WIDTH, "height": HEIGHT})
                run = StreamRun(
                    scene, page, voice, f"scene-{scene['id']}" if standin else model, size, big, aims
                )
                if standin:
                    standin.runs.append(run)
                try:
                    async with asyncio.timeout(180):
                        done = await run.go(server)
                except Exception as e:  # noqa: BLE001
                    done = broken(scene, [repr(e), *run.errors]) | {"clicks": [], "lag": 0}
                await page.close()
                results.append(done)
                keep(results)
                print(
                    done["id"],
                    done["kind"],
                    "ok" if done["ok"] else f"MISS {done['wrong']} {done['errors']}",
                    flush=True,
                )

        await asyncio.gather(*(work() for _ in range(at_once)))
        await browser.close()
    return sorted(results, key=lambda r: r["id"])


def report(results: list[dict]) -> None:
    summary(results)
    took = sorted(t for r in results for t in r["took"])
    if took:
        print(
            f"a second takes the model {statistics.median(took):.2f} s, 95% {took[int(len(took) * 0.95)]:.2f} s;"
            f" scenes more than 1 s behind: {sum(r['lag'] > 1 for r in results)}"
        )
    clicks = [c for r in results for c in r["clicks"]]
    print(f"calls the server refused: {sum('refused' in c for r in results for c in r.get('calls', ()))}")
    print(f"clicks {len(clicks)}, on a button {sum(bool(c['name']) for c in clicks)}")


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("server", nargs="?")
    p.add_argument("--model", default="stand-in")
    p.add_argument("--standin", choices=["right", "idle"])
    p.add_argument("--voice", type=Path)
    p.add_argument("--pixels", action="store_true")
    p.add_argument("--big", action="store_true", help="a picture of 952x560, which needs vllm_omni.patch")
    p.add_argument("--aims", action="store_true", help="hold a click back where the screen has changed")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--many", type=int, default=300)
    p.add_argument("--at-once", type=int, default=4)
    p.add_argument("--minutes", type=float, default=90)
    p.add_argument("--out", required=True)
    p.add_argument("--speak", action="store_true", help="only speak all requests, and keep them for later")
    a = p.parse_args()

    setup = {"model": a.standin or a.model, "path": "alone", "words": "sound", "world": "live", "speed": 1}
    setup |= {"seed": a.seed, "many": a.many, "big": a.big, "pixels": a.pixels, "aims": a.aims}

    def keep(results):
        write(a.out, setup, results)

    size = (WIDTH, HEIGHT) if a.pixels else (1000, 1000)
    chosen, until = scenes(a.seed, a.many), time.time() + a.minutes * 60
    if a.speak:
        voice = Voice(a.voice)
        for scene in chosen:
            for text in [scene["goal"], *(e["say"] for e in scene["events"] if "say" in e)]:
                voice.say(text)
        voice.keep()
        return
    if a.standin:
        standin = StandIn(a.standin)
        async with websockets.serve(standin, "127.0.0.1", 0, max_size=1 << 26) as served:
            where = f"ws://127.0.0.1:{served.sockets[0].getsockname()[1]}"
            results = await play(
                chosen, where, a.model, Silence(), size, a.at_once, until, keep, a.big, standin, a.aims
            )
    else:
        results = await play(
            chosen, a.server, a.model, Voice(a.voice), size, a.at_once, until, keep, a.big, aims=a.aims
        )
    report(results)


if __name__ == "__main__":
    asyncio.run(main())
