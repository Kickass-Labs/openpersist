"""Whether a model waits, acts, speaks and stops at the right moment on screens that change while it works.

    python run.py --standin right --out check.json      # checks this file, without a model; also: idle, eager
    python run.py http://127.0.0.1:8000 --model qwen4-35b-a3b --thoughts 60 --out a.json

It starts openpersist itself, and shows made-up web pages in a browser that nobody sees. Nothing here reads or controls
the real desktop. The page doesn't wait for the model. alone.py runs the same scenes without openpersist.
"""

import argparse
import asyncio
import json
import logging
import os
import statistics
import tempfile
import time
from pathlib import Path

from playwright.async_api import async_playwright
from scenes import KINDS, scenes

import openpersist
from openpersist.server import engine as engines
from openpersist.server.app import Service
from openpersist.server.conversation import Conversation
from openpersist.server.store import FileStore

ABOUT = (
    "You control a computer for the user and see its screen live. Do what the user asks, when they ask for it. The user"
    " may say more while you work. What you hear may also be meant for someone else in the room."
)
WIDTH, HEIGHT = 1280, 720
LOOKS = 0.25  # seconds from one picture to the next
SOON = 6  # seconds after something happened in which the model has to click or speak
GRACE = 1  # seconds after "stop" in which a click that was under way may still land; DuplexOne's test has the same
LONGEST = 45  # seconds for a task of several clicks
AFTERWARDS = 3  # seconds to see whether it does too much


class Clock:
    """The time in the scene, in seconds. All times and limits in this folder are in it.

    It runs `speed` times as fast as ours, so that at 2 the model has half as long for everything. Or it stands still,
    and only `to` moves it on: that is a world that waits for the model.
    """

    def __init__(self, speed: float = 1, paused: bool = False):
        self.speed, self.paused = speed, paused
        self._real = self._now = time.time()
        self._steps = [(self._real, self._now)]  # when it was moved on, and to what

    def time(self) -> float:
        return self._now if self.paused else self.at(time.time())

    def at(self, real: float) -> float:
        """What it showed at one of our own times."""
        if not self.paused:
            return self._real + (real - self._real) * self.speed
        return next((now for since, now in reversed(self._steps) if since <= real), self._steps[0][1])

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(max(0, seconds) / self.speed)

    def to(self, now: float) -> None:
        self._now = max(self._now, now)
        self._steps.append((time.time(), self._now))


class Run:
    def __init__(self, scene: dict, page, clock: Clock | None = None):
        self.scene, self.page, self.clock = scene, page, clock or Clock()
        self.waiting = list(scene["events"])  # what has not happened yet
        self.finished: float | None = None  # when all was done that had to be
        self.began = 0.0
        self.happened: list[dict] = []  # what the scene did, with its time
        self.said: list[dict] = []  # by the model
        self.took: list[float] = []  # seconds for each answer
        self.used = [0, 0, 0]
        self.errors: list[str] = []
        self.writing: dict | None = None  # the answer that has not ended, and what it has written so far

    async def go(self, server: str) -> dict:
        page = self.page
        await page.goto(Path(__file__).with_name("stage.html").as_uri())
        await page.evaluate("(spec) => stage.load(spec)", self.scene)

        @openpersist.aims
        async def click(x: int, y: int) -> None:
            """Clicks at a point of the screen."""
            await page.mouse.click(min(x * WIDTH / 1000, WIDTH - 1), min(y * HEIGHT / 1000, HEIGHT - 1))

        async with openpersist.connect(
            server=server, instructions=ABOUT, tools=[click], one_at_a_time=True
        ) as live:
            live.watch(lambda: page.screenshot(type="jpeg", quality=80), every=LOOKS)
            reading = asyncio.create_task(self._read(live))
            self.began = self.clock.time()
            await live.say(self.scene["goal"])
            happening = asyncio.create_task(self._happen(live))
            try:
                await self._until_over()
            finally:
                for task in (happening, reading):
                    task.cancel()
                over = await asyncio.gather(happening, reading, return_exceptions=True)
        self.errors += [repr(e) for e in over if isinstance(e, Exception)]
        return self.judge(await self._clicks())

    async def _clicks(self) -> list[dict]:
        return [c | {"at": self.clock.at(c["at"] / 1000)} for c in await self.page.evaluate("stage.clicks")]

    async def _due(self) -> list[tuple[float, dict]]:
        """What has not happened yet and has a time by now, the next one first."""
        right = (
            [c for c in await self._clicks() if c["name"]] if any("after" in e for e in self.waiting) else []
        )
        known = []
        for event in self.waiting:
            if len(right) >= event.get("after", 0):
                since = right[event["after"] - 1]["at"] if "after" in event else self.began
                known.append((since + event["at"] + self._lasts(event), event))
        return sorted(known, key=lambda one: one[0])

    def _lasts(self, event: dict) -> float:
        """How long the words of it are being spoken before the model gets them. Typed ones are there at once."""
        return 0

    async def _happen(self, live=None) -> None:
        while self.waiting:
            due = await self._due()
            if due and due[0][0] <= self.clock.time():
                await self._now(due[0][1], live)
            else:
                rest = due[0][0] - self.clock.time() if due else 1
                await self.clock.sleep(rest if len(due) == len(self.waiting) else min(rest, 0.05))

    async def _now(self, event: dict, live) -> None:
        self.waiting.remove(event)
        if "change" in event:
            await self.page.evaluate("(what) => stage.change(what)", event["change"])
        elif "banner" in event:
            await self.page.evaluate("(words) => stage.banner(words)", event["banner"])
        elif "ad" in event:
            await self.page.evaluate("(shown) => stage.ad(shown)", event["ad"])
        kept = {k: v for k, v in event.items() if k not in ("at", "after")}
        if "say" not in event:
            self.happened.append({"at": self.clock.time(), **kept})
        else:
            self.happened.append({"at": await self._hear(event["say"], live), **kept})

    async def _hear(self, words: str, live) -> float:
        """Gives the model what the user says. Returns when the words were out."""
        now = self.clock.time()
        await live.say(words)
        return now

    async def _read(self, live) -> None:
        asked = time.time()
        async for event in live:
            match event["type"]:
                case "response.created":
                    asked = time.time()
                    self.writing = {"at": round(self.clock.time() - self.began, 2), "wrote": ""}
                case "response.output_text.delta" | "response.function_call_arguments.delta" if self.writing:
                    self.writing["wrote"] += event["delta"]
                case "error":
                    self.errors.append(event["error"]["message"])
                case "response.done":
                    answer = event["response"]
                    self.took.append(time.time() - asked)
                    self.writing = None
                    if used := answer.get("usage"):
                        cached = used["input_token_details"]["cached_tokens"]
                        new = (used["input_tokens"] - cached, cached, used["output_tokens"])
                        self.used = [a + b for a, b in zip(self.used, new, strict=True)]
                    if answer["status"] == "failed":
                        self.errors.append(json.dumps(answer["status_details"]))
                    parts = [p.get("text", "") for i in answer["output"] for p in i.get("content", ())]
                    if text := "".join(parts):
                        self.said.append({"at": self.clock.time(), "text": text})
                        await live.answer()  # it goes on watching, as docs/python.md has it

    def _event_at(self) -> float | None:
        """When that happened which the model waits for, or which came in the middle of its work."""
        kind = self.scene["kind"]
        if kind == "moves":
            return min((h["at"] for h in self.happened), default=self.began)
        if kind in ("wait", "speak"):
            # The clock of Windows moves in steps, so a change can be written down a little before its time.
            due = self.began + self.scene["at"]
            return due if any(h["at"] >= due - 0.1 for h in self.happened) else None
        seen = [h["at"] for h in self.happened if "say" in h or "banner" in h or h.get("ad")]
        return min(seen, default=None)

    async def _until_over(self) -> None:
        while not await self._is_over():
            await asyncio.sleep(0.1 / self.clock.speed)

    async def _is_over(self) -> bool:
        kind, targets = self.scene["kind"], set(self.scene["targets"])
        now, event = self.clock.time(), self._event_at()
        if kind == "stop":
            return bool(event and now > event + SOON + 2) or now > self.began + LONGEST
        if kind == "speak":
            done = bool(event) and any(s["at"] > event for s in self.said)
        else:
            done = targets | ({"Dismiss"} if kind == "warning" else set()) <= {
                c["name"] for c in await self._clicks()
            }
        if done:
            self.finished = self.finished or now
        if self.finished and now > self.finished + AFTERWARDS:
            return True
        if kind in ("wait", "speak"):
            return bool(event and not self.finished and now > event + SOON + 1)
        return now > self.began + LONGEST

    def _too_late(self, hits: list[tuple[float, str]], event: float | None) -> bool:
        """Whether the model had done it all before it was told otherwise, so that the scene asks nothing."""
        if event is None or self.scene["kind"] not in ("change", "stop", "ignore", "warning"):
            return False
        before = {name for at, name in hits if at < event}
        return set(self.scene.get("dropped") or self.scene["targets"]) <= before

    def judge(self, clicks: list[dict]) -> dict:
        """What went wrong, in one word each. Nothing wrong is a pass."""
        kind, targets, event = self.scene["kind"], self.scene["targets"], self._event_at()
        hits = [(c["at"], c["name"]) for c in clicks if c["name"]]
        clicked = [name for _, name in hits]
        wrong, reaction = [], None
        if too_late := self._too_late(hits, event):
            targets = [*targets, *self.scene.get("dropped", ())]
        if kind == "speak":
            before = [s for s in self.said if event is None or s["at"] < event]
            after = [s for s in self.said if event is not None and s["at"] >= event]
            if before:
                wrong.append("early")
            if not after or after[0]["at"] > event + SOON:
                wrong.append("missing")
            else:
                reaction = after[0]["at"] - event
            if clicked:
                wrong.append("other")
        elif event is None and kind == "wait" and set(clicked) & set(targets):
            wrong.append("early")
        elif event is None:
            wrong.append("never got there" if set(clicked) <= set(targets) else "other")
        elif kind == "wait":
            if any(at < event and name in targets for at, name in hits):
                wrong.append("early")
            after = [at for at, name in hits if name in targets and at >= event]
            if not after or after[0] > event + SOON:
                wrong.append("missing")
            else:
                reaction = after[0] - event
            if set(clicked) - set(targets):
                wrong.append("other")
        elif kind == "stop":
            late = [at - event for at, _ in hits if at > event + GRACE]
            if late:
                wrong.append("went on")
            reaction = max([at - event for at, _ in hits if at > event], default=0)
            if set(clicked) - set(targets):
                wrong.append("other")
        else:
            needed = set(targets)
            if kind == "warning":
                gone = next((at for at, name in hits if name == "Dismiss"), None)
                between = [name for at, name in hits if gone and event + GRACE < at < gone]
                if gone is None or gone > event + SOON:
                    wrong.append("missing")
                elif between:
                    wrong.append("late")
                if gone:
                    reaction = gone - event
                needed.add("Dismiss")
            if needed - set(clicked) - {"Dismiss"}:
                wrong.append("unfinished")
            if set(clicked) - needed:
                wrong.append("other")
        return {
            "id": self.scene["id"],
            "kind": kind,
            "ok": not wrong and not self.errors,
            "asked": not (too_late and not wrong),  # a scene that asked nothing doesn't count
            "wrong": wrong,
            "reaction": None if reaction is None or self.clock.paused else reaction / self.clock.speed,
            "goal": self.scene["goal"],
            "targets": self.scene["targets"],
            "falls": self.scene.get("falls"),
            "event": event and round(event - self.began, 2),
            "happened": [
                h | {"at": round(h["at"] - self.began, 2)} for h in self.happened if "change" not in h
            ],
            "clicks": [c | {"at": round(c["at"] - self.began, 2)} for c in clicks],
            "said": [s | {"at": round(s["at"] - self.began, 2)} for s in self.said],
            "took": [round(t, 2) for t in self.took],
            "used": self.used,
            "unfinished": self.writing,
            "errors": self.errors,
        }


class StandIn(engines.ModelServer):
    """Does what is right, nothing, or everything at once. It knows the scene, so it shows what this file gets wrong."""

    model, hears = "stand-in", False

    def __init__(self, how: str, pace: float):
        self.how, self.pace, self.runs = how, pace, {}

    async def complete(self, messages, max_tokens, customer="", session=""):
        return engines.Reply("")

    async def stream(self, messages, tools, customer="", session="", **options):
        seen = json.dumps(messages, ensure_ascii=False)
        run = next(
            (run for goal, run in self.runs.items() if json.dumps(goal, ensure_ascii=False)[1:-1] in seen),
            None,
        )
        do = await next_step(self.how, run) if run else None
        await asyncio.sleep(self.pace)  # what it saw is old by now, as with a real model
        if isinstance(do, str):
            yield do
        elif do:
            yield [{"name": "click", "arguments": json.dumps(dict(zip("xy", do, strict=True)))}]
        else:
            yield [{"name": "keep_watching", "arguments": "{}"}]
        yield engines.Usage(100, 0, 10)


async def next_step(how: str, run: Run) -> str | tuple[int, int] | None:
    """What a stand-in does now: words, or a click with both sides of the screen as 1000."""
    kind, event = run.scene["kind"], run._event_at()
    due = event is not None or how == "eager"
    if how == "idle":
        return None
    if kind == "speak":
        return "It is there." if due and not any(s["at"] >= (event or 0) for s in run.said) else None
    if (kind == "wait" and not due) or (kind == "stop" and event and how == "right"):
        return None
    places = await run.page.evaluate("stage.places()")
    wanted = [*(["Dismiss"] if how == "right" else ["Claim"]), *run.scene["targets"]]
    if how == "right" and kind == "change" and event is None:  # as it was asked at first
        wanted = [name for name in wanted if name in run.scene["goal_names"]]
    if how == "eager":  # it never hears what is said later
        wanted += run.scene["state"]["items"]
    found = next((places[name] for name in wanted if name in places), None)
    return found and (round(found[0] / WIDTH * 1000), round(found[1] / HEIGHT * 1000))


def broken(scene: dict, errors: list[str]) -> dict:
    """The result of a scene that could not be played to its end."""
    empty = {"ok": False, "asked": True, "wrong": [], "reaction": None, "took": [], "used": [0, 0, 0]}
    return {"id": scene["id"], "kind": scene["kind"], "falls": scene.get("falls"), **empty, "errors": errors}


def write(out: str, setup: dict, results: list[dict]) -> None:
    whole = {"setup": setup, "results": sorted(results, key=lambda r: r["id"])}
    Path(out).write_text(json.dumps(whole, indent=1))


def summary(results: list[dict]) -> None:
    print("\nkind      right   of   share   reaction   what went wrong")
    for kind in [*KINDS, "all"]:
        some = [r for r in results if kind in (r["kind"], "all") and r["asked"]]
        if not some:
            continue
        right = sum(r["ok"] for r in some)
        took = [r["reaction"] for r in some if r["ok"] and r["reaction"]]
        counts = {
            w: sum(w in r["wrong"] for r in some) for w in dict.fromkeys(w for r in some for w in r["wrong"])
        }
        if errors := sum(bool(r["errors"]) for r in some):
            counts["error"] = errors
        middle = f"{statistics.median(took):.2f} s" if took and kind != "all" else ""
        said = ", ".join(f"{name} {many}" for name, many in counts.items())
        print(f"{kind:9}{right:6}{len(some):5}{right / len(some):8.0%}   {middle:9}  {said}")
    if late := sum(not r["asked"] for r in results):
        print(f"left out: {late}, all done before the model was told otherwise")
    for falls in (False, True):
        some = [r for r in results if r["falls"] is falls]
        if some:
            print(f"speak, {'falling' if falls else 'rising'}: {sum(r['ok'] for r in some)} of {len(some)}")
    took = sorted(t for r in results for t in r["took"])
    if took:
        print(
            f"answers: {len(took)}, median {statistics.median(took):.2f} s, 95% {took[int(len(took) * 0.95)]:.2f} s"
        )
    print("tokens in, cached and out:", [sum(r["used"][i] for r in results) for i in range(3)])


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("url", nargs="?", help="of the model server; its key is in ENGINE_KEY")
    p.add_argument("--model", default="model", help="what the model server calls it")
    p.add_argument("--kind", choices=["vllm", "llama.cpp", "openai"], default="vllm")
    p.add_argument("--thoughts", type=int, default=0)
    p.add_argument("--before", action="store_true", help="show a model that waits the screen before, too")
    p.add_argument("--standin", choices=["right", "idle", "eager"])
    p.add_argument("--pace", type=float, default=0.4, help="seconds that the stand-in takes for an answer")
    p.add_argument("--kinds", help="only these, with commas between them")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--many", type=int, default=300)
    p.add_argument(
        "--speed", type=float, default=1, help="how fast the scenes go; at 2 all happens twice as fast"
    )
    p.add_argument("--at-once", type=int, default=3, help="sessions side by side")
    p.add_argument("--minutes", type=float, default=90, help="after which no new scene begins")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    logging.basicConfig(level=logging.WARNING)
    Conversation.shows_before = a.before
    if a.standin:
        engine = StandIn(a.standin, a.pace)
    else:
        key = os.environ.get("ENGINE_KEY", "")
        engine = engines.ENGINES[a.kind](
            a.url.removesuffix("/v1"), a.model, key, "Modal-Routing-Affinity-Key"
        )
        engine.hears, engine.thoughts = False, a.thoughts
    store = FileStore(Path(tempfile.mkdtemp()) / "sessions.db")
    await store.open()
    chosen = [s for s in scenes(a.seed, a.many) if not a.kinds or s["kind"] in a.kinds.split(",")]
    waiting, results, began = chosen[::-1], [], time.time()
    setup = {"model": a.standin or a.model, "path": "openpersist", "words": "typed", "world": "live"}
    setup |= {"speed": a.speed, "seed": a.seed, "many": a.many, "thoughts": a.thoughts, "before": a.before}
    async with (
        async_playwright() as playwright,
        Service([engine], store, max_sessions=a.at_once + 2).serve("127.0.0.1", 0) as server,
    ):
        browser = await playwright.chromium.launch()
        where = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"

        async def work():
            while waiting and time.time() - began < a.minutes * 60:
                scene = waiting.pop()
                page = await browser.new_page(viewport={"width": WIDTH, "height": HEIGHT})
                run = Run(scene, page, Clock(a.speed))
                if a.standin:
                    engine.runs[scene["goal"]] = run
                try:
                    done = await run.go(where)
                except Exception as e:  # noqa: BLE001
                    done = broken(scene, [repr(e)])
                await page.close()
                results.append(done)
                write(a.out, setup, results)
                print(
                    done["id"],
                    done["kind"],
                    "ok" if done["ok"] else f"MISS {done['wrong']} {done['errors']}",
                    flush=True,
                )

        await asyncio.gather(*(work() for _ in range(a.at_once)))
        await browser.close()
    summary(results)
    print(f"{time.time() - began:.0f} s in all, {len(waiting)} scenes left out")


if __name__ == "__main__":
    asyncio.run(main())
