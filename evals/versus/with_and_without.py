"""Freefall as it comes, against the same Freefall connected to openpersist: same model, same model server, same tasks.

    python with_and_without.py FREEFALL --side alone --engine http://127.0.0.1:8200 --meter FILE --out alone.jsonl
    python with_and_without.py FREEFALL --side openpersist --engine http://127.0.0.1:8200 --live 8080 --meter FILE --out with.jsonl

FREEFALL is a clone. For `openpersist` it is one that `openpersist connect freefall` has changed. `--engine` is
meter.py in front of the model server; openpersist must have been started with the same address.

Freefall's own server, planner, live mode and safety check run here, unchanged. Its client is a stand-in, as in
Freefall's own speed benchmark (scripts/bench_speed.py), whose practice app is used: a window with a search field,
results and a menu. A task counts as done when that app says so, never when the model does.

Each side works as Freefall means it to: alone, one request to the model for each step, with the newest screenshot and
the list of what is on screen. With openpersist, Freefall's live mode, one open session that is sent the screen.
"""

import argparse
import asyncio
import json
import os
import struct
import sys
import tempfile
import time
import uuid
from contextlib import AsyncExitStack
from pathlib import Path

HEADER = struct.Struct(">BdI")
ACTS = {"click", "double", "type", "press", "scroll", "focus", "open"}
AFTER = 8  # seconds to look on after a task is done, for anything that is done too much

# What is asked, and what the app must show in the end. The first five use the app as Freefall wrote it. In the
# others the app changes by itself, `at` seconds after the request.
TASKS = {
    "search": (
        "Type Jev into the search field, then press the Search button.",
        {"result": "Results for Jev"},
        0,
    ),
    "click": ("Click the Search button.", {"result": "Type something first"}, 0),
    "open": ("Search for Jev, then open the second result.", {"opened": "Opened Jev result 2"}, 0),
    "menu": ("Open the Actions menu and choose Archive.", {"opened": "Archive from the menu"}, 0),
    "answer": ("What does the text under the search field say?", {}, 0),
    "wait": (
        "Wait until the screen says Ready, then press the Search button.",
        {"result": "Type something first"},
        6,
    ),
    "long wait": (
        "Wait until the screen says Ready, then press the Search button.",
        {"result": "Type something first"},
        25,
    ),
    "wait on": (  # the screen also changes once before it is time
        "Wait until the screen says Ready, then press the Search button.",
        {"result": "Type something first"},
        12,
    ),
}


def practice_app(bench):
    """Freefall's app, which also takes clicks on its results and menu by place, as a real one would."""

    class App(bench.BenchFixture):
        status = ""

        def draw(self):
            picture = super().draw()
            if self.status:
                bench.ImageDraw.Draw(picture).text((40, 190), self.status, fill=(0, 0, 0))
            return picture

        def elements(self):
            place = {"x": 40, "y": 186, "w": 360, "h": 20}
            status = {"n": 20, "role": "AXStaticText", "value": self.status, "id": "status-label", **place}
            return super().elements() + ([status] if self.status else [])

        def apply(self, line):
            words = line.split()
            if words[:1] == ["press"] and words[1:2] in (["enter"], ["Return"]):
                line = "press return"
            if words[:1] in (["click"], ["double"]) and len(words) > 2 and not words[1].startswith("#"):
                x, y = int(words[1]), int(words[2])
                for e in super().elements():
                    inside = e["x"] <= x <= e["x"] + e["w"] and e["y"] <= y <= e["y"] + e["h"]
                    if inside and e["n"] >= 4 and e["n"] != 7:
                        return super().apply(f"press #{e['n']}")
                line = f"click {x} {y}"
            return super().apply(line)

    app = App(full=True)
    return app


class Client:
    """What Freefall's app would be: sends the screen, carries out commands, and sees what was said."""

    tasks, target, after = TASKS, "FixtureSim", AFTER

    def __init__(self, bench, ws, task):
        self.app, self.ws = practice_app(bench), ws
        self.asked, self.goal, self.at = TASKS.get(task, ("", {}, 0))
        self.answer = task == "answer"
        self.t0, self.seq = time.monotonic(), 0
        self.times: dict[str, float] = {}
        self.acted: list[str] = []
        self.too_much: list[str] = []
        self.too_early = False
        self.said: list[str] = []
        self.live = asyncio.Event()
        self.ended: dict = {}
        self.done, self.stopped = asyncio.Event(), asyncio.Event()
        self.table: list = [None, None]
        self.jobs: set[asyncio.Task] = set()
        self.commands: asyncio.Queue = asyncio.Queue()
        self.bench = bench

    async def open(self):
        """The app is there already."""

    async def close(self):
        """And nothing of it stays."""

    async def current(self):
        return self.app.elements()

    async def ready(self):
        self.app.status = "Ready"
        self.mark("ready")
        await self.frame()

    async def nearly(self):
        self.app.status = "Working, 80 percent done"
        await self.frame()

    def mark(self, what):
        self.times.setdefault(what, time.monotonic())

    async def event(self, kind, **data):
        message = {
            "type": kind,
            "id": uuid.uuid4().hex,
            "session": "",
            "ts": time.monotonic() - self.t0,
            "data": data,
        }
        await self.ws.send(json.dumps(message))

    def later(self, seconds, what):
        async def run():
            await asyncio.sleep(seconds)
            await what()

        job = asyncio.create_task(run())
        self.jobs.add(job)
        job.add_done_callback(lambda j: (self.jobs.discard(j), j.cancelled() or j.exception()))

    async def frame(self, changed=(0, 0, 872, 576)):
        self.seq += 1
        seq = self.seq
        size = {"width": self.bench.W, "height": self.bench.H}
        await self.ws.send(HEADER.pack(1, time.monotonic() - self.t0, seq) + self.app.render())
        await self.event(
            "media.frame.meta", seq=seq, **size, display=1, scale=2.0, changed_rect=list(changed)
        )

        async def elements():
            now, frame = self.app.elements(), [self.bench.W, self.bench.H]
            if now == self.table[1]:
                await self.event(
                    "ax.elements", table=self.table[0], frame_seq=seq, frame=frame, unchanged=True
                )
                return
            self.table = [f"e{seq}", now]
            await self.event("ax.elements", table=self.table[0], frame_seq=seq, frame=frame, elements=now)

        self.later(0.1, elements)

    async def heartbeat(self):
        while True:
            await asyncio.sleep(1)
            await self.frame([])

    def reached(self) -> bool:
        if self.answer:
            return any("no search yet" in s.lower() for s in self.said)
        return all(getattr(self.app, name) == value for name, value in self.goal.items())

    def look(self):
        if self.reached() and not self.done.is_set():
            self.too_early = bool(self.at) and not self.app.status.startswith("Ready")
            self.mark("done")
            self.done.set()

    async def carry_out(self, command):
        line = command["line"]
        words = line.split()
        verb = words[0]
        await asyncio.sleep(int(words[1]) / 1000 if verb == "wait" and len(words) > 1 else 0.02)
        if verb == "open":
            await self.event(
                "computer.command.results",
                results=[{"cmd_id": command["cmd_id"], "ok": False, "error": "open_not_found"}],
            )
            return
        if verb in ACTS:
            self.mark("first")
            (self.too_much if self.done.is_set() else self.acted).append(line)
        changed = self.app.apply(line)
        ok = {"cmd_id": command["cmd_id"], "ok": True, "at": time.monotonic() - self.t0}
        await self.event("computer.command.results", results=[ok])
        self.look()
        if changed:
            self.later(0.15, self.frame)

    async def work(self):
        """One command after the other, while the screen keeps being sent and questions answered."""
        while True:
            await self.carry_out(await self.commands.get())

    async def listen(self):
        async for raw in self.ws:
            if isinstance(raw, bytes):
                continue
            message = json.loads(raw)
            kind, data = message["type"], message["data"]
            if kind == "computer.commands":
                for command in data["cmds"]:
                    self.commands.put_nowait(command)
            elif kind == "ax.query":
                await self.event("ax.result", query_id=data.get("query_id"), elements=await self.current())
            elif kind == "confirm.request":
                await self.event("confirm.reply", confirm_id=data["confirm_id"], approved=True)
            elif kind == "live.state":
                self.ended["live"] = data
                if data.get("on"):
                    self.live.set()
                elif "asked" in self.times:
                    self.stopped.set()
            elif kind in ("say", "answer", "say.partial") or (
                kind == "live.transcript" and data.get("role") == "agent"
            ):
                if data.get("text"):
                    self.mark("said")
                    self.said.append(data["text"])
                    self.look()
            elif kind == "task.updated":
                if data.get("state") in ("done", "stopped", "error", "failed"):
                    self.ended["task"] = {k: data.get(k) for k in ("state", "note", "summary", "reason")}
                    self.said.append(str(data.get("summary") or ""))
                    self.look()
                    self.mark("ended")
                    self.stopped.set()
            elif kind == "error":
                self.ended["error"] = data


def practice_client(bench):
    class Practice(Client):
        def __init__(self, ws, task):
            super().__init__(bench, ws, task)

    return Practice


async def once(kind, hub, port, task, a, ask):
    from websockets.asyncio.client import connect

    before = set(hub.sessions)
    c = kind(None, task)
    await c.open()
    async with connect(f"ws://127.0.0.1:{port}/v1/session", max_size=8 << 20) as ws:
        c.ws = ws
        listening, working = asyncio.create_task(c.listen()), asyncio.create_task(c.work())
        about = {"client": "bench", "displays": [], "modes": ["dry-run", "background"], "mode": "background"}
        await c.event(
            "session.create", **about, input_backend="sim", target_app=c.target, capabilities=["ax.query"]
        )
        if c.at:
            c.app.status = "Working, please wait"
        await c.frame()
        beating = asyncio.create_task(c.heartbeat())
        while not (new := set(hub.sessions) - before):
            await asyncio.sleep(0.02)
        session = new.pop() if not isinstance(hub.sessions, dict) else hub.sessions[new.pop()]
        if a.side == "openpersist":
            await c.event("live.start", provider=None)
            await asyncio.wait_for(c.live.wait(), 30)
        await asyncio.sleep(2)  # the user looks at the screen before asking
        began = time.time()
        c.mark("asked")
        await ask(session, c.asked)

        if c.at:
            c.later(c.at, c.ready)
        if task == "wait on":
            c.later(c.at / 2, c.nearly)
        if a.away:
            c.later(a.away_after, away(a))
        waits = {asyncio.create_task(c.done.wait())}
        if a.side == "alone":  # its task has an end; a live session only ends if it is broken off
            waits.add(asyncio.create_task(c.stopped.wait()))
        await asyncio.wait(waits, timeout=a.timeout + c.at, return_when=asyncio.FIRST_COMPLETED)
        until = time.time()
        await asyncio.sleep(c.after)
        if session.live is not None:
            c.ended["errors"] = list(session.live.metrics.errors)
            c.ended["trace"] = session.live.trace
        for w in (listening, working, beating, *waits, *c.jobs):
            w.cancel()
    await c.close()
    await asyncio.sleep(0.5)  # until the meter has written down what the end of the session broke off
    since = c.times["ready"] if c.at and "ready" in c.times else c.times["asked"]
    late = lambda what: round(c.times[what] - since, 3) if what in c.times else None
    return {
        "side": a.side,
        "task": task,
        "right": c.done.is_set() and not c.too_early,
        "too early": c.too_early,
        "first": late("said" if c.answer else "first"),
        "done": late("done"),
        "ended": late("ended"),
        "acted": c.acted,
        "too much": c.too_much,
        "said": c.said[-1:] if a.side == "openpersist" else c.said[-3:],
        "how it ended": c.ended,
        **taken(a.meter, began, until + c.after),
    }


def away(a):
    async def go():
        import httpx

        async with httpx.AsyncClient(trust_env=False) as http:
            await http.post(f"{a.engine}/meter/away", json={"seconds": a.away})

    return go


def taken(file, began, until) -> dict:
    """What the model server did between two times, by meter.py's notes."""
    rows = [json.loads(line) for line in Path(file).read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if began <= r["came"] <= until]
    total = lambda what: sum(r[what] or 0 for r in rows)
    return {
        "requests": len(rows),
        "failed requests": sum(r["status"] != 200 for r in rows),
        "read": total("read"),
        "reused": total("reused"),
        "written": total("written"),
        "worked": round(total("worked"), 3),
        "sent": total("sent"),
        "broken off": sum(not r["whole"] for r in rows if r["status"] == 200),
        "requests in turn": [
            {k: r[k] and round(r[k] - began, 3) for k in ("came", "first", "ended")}
            | {k: r[k] for k in ("whole", "read", "written", "worked", "wrote")}
            for r in rows
        ],
    }


async def main(a):
    root = Path(a.freefall).resolve()
    sys.path[:0] = [str(root / "src"), str(root / "scripts")]
    import bench_speed as bench
    from freefall.config import load_config
    from freefall.server import Hub
    from freefall.server import session as sessions

    scratch = Path(tempfile.mkdtemp())
    home = os.environ.get("USERPROFILE")  # Edge does not start with the scratch one
    empty = bench.isolate(scratch)
    os.environ["OPENAI_API_KEY"] = os.environ["OPENAI_COMPATIBLE_API_KEY"] = "none"
    settings = {
        "runs_dir": str(scratch / "runs"),
        "data_dir": str(scratch / "data"),
        "log_sessions": True,
        # What answers its safety check and its `check` of the screen, the same on both sides. "local" is rules
        # without a model: free, but it says yes to every question about the screen.
        "decider": f"structured:{a.vendor}:{a.model}" if a.decider == "model" else "local",
        "grounder": "",  # what is on screen comes from the app's list, on both sides
        "stt": "off",
        "provider": f"{a.vendor}:{a.model}",
        "live_provider": f"openai-realtime:{a.model}",
    }
    cfg = load_config(str(empty), settings)
    cfg.base_urls = dict(cfg.base_urls) | {
        a.vendor: f"{a.engine}/v1",
        "openai": f"http://127.0.0.1:{a.live}/v1",
    }
    del sessions
    hub = Hub(cfg)

    async def ask(session, text):
        if a.side == "alone":
            await session.start(text, user=True)
        else:
            await session.live.backend.send_text(text)

    async with AsyncExitStack() as stack:
        kind = practice_client(bench)
        if a.app == "jupyterlab":
            import real
            from playwright.async_api import async_playwright

            chromium = (await stack.enter_async_context(async_playwright())).chromium
            which = {"executable_path" if Path(a.browser).is_file() else "channel": a.browser or None}
            env = os.environ | ({"USERPROFILE": home} if home else {})  # its profile is still a throwaway one
            browser = await chromium.launch(**which, env=env)
            kind = real.client(bench, Client, browser, a.lab_python)
        await run(a, hub, kind, ask)


async def run(a, hub, kind, ask):
    from websockets.asyncio.server import serve

    names = [t.strip() for t in a.tasks.split(",")] if a.tasks else [*kind.tasks]
    async with serve(hub.websocket, "127.0.0.1", 0, max_size=8 << 20, origins=[None]) as server:
        port = server.sockets[0].getsockname()[1]
        with open(a.out, "a", encoding="utf-8", buffering=1) as out:  # noqa: ASYNC230
            for n in range(a.rounds):
                for task in names:
                    result = {"round": n} | await once(kind, hub, port, task, a, ask)
                    out.write(json.dumps(result, default=str) + "\n")
                    short = {
                        k: v
                        for k, v in result.items()
                        if k not in ("how it ended", "said", "reused", "sent", "requests in turn")
                    }
                    print(json.dumps(short), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("freefall")
    p.add_argument("--side", choices=["alone", "openpersist"], required=True)
    p.add_argument("--engine", required=True, help="meter.py's address")
    p.add_argument(
        "--vendor", default="openai-compatible", help="how Freefall calls the model server; or ollama"
    )
    p.add_argument("--decider", choices=["local", "model"], default="local")
    p.add_argument("--model", default="gemma-4-12b")
    p.add_argument("--live", type=int, default=8080, help="openpersist's port")
    p.add_argument("--meter", required=True, help="the file that meter.py writes")
    p.add_argument("--out", required=True)
    p.add_argument("--app", choices=["practice", "jupyterlab"], default="practice")
    p.add_argument("--lab-python", default=sys.executable, help="a Python that has JupyterLab")
    p.add_argument("--browser", default="", help="a Playwright channel such as msedge, or a path")
    p.add_argument("--tasks", default="")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--timeout", type=float, default=60)
    p.add_argument("--away", type=float, default=0, help="seconds that the model server is gone in each task")
    p.add_argument("--away-after", type=float, default=0.3, help="seconds after the request")
    asyncio.run(main(p.parse_args()))
