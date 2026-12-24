"""Does trimming old frames cost accuracy? Plays the same tasks against two running session services.

    python evals/trimming.py trimmed=ws://127.0.0.1:8080 full=ws://127.0.0.1:8081

The real client drives a drawn screen in place of a browser, on the real clock. Tasks run one at a time, and
the services take turns, so both see the same conditions. docs/evals.md says how to start the second service.
"""

import argparse
import asyncio
import contextlib
import io
import json
import time
from collections import defaultdict
from urllib.parse import urlencode

from tasks import TASKS, LongWatch, Remember, Task
from websockets.asyncio.client import connect

from openpersist.client.live import Live


class DrawnBrowser:
    """Stands in for `openpersist.client.browser.Browser`."""

    def __init__(self, task: Task):
        self.task = task
        self.started = time.monotonic()
        self.live: Live

    @property
    def now(self) -> float:
        return time.monotonic() - self.started

    async def picture(self) -> bytes:
        out = io.BytesIO()
        self.task.draw(self.now).save(out, "JPEG", quality=85)
        return out.getvalue()

    async def risk(self, name: str, arguments: dict) -> None:
        return None

    async def act(self, name: str, arguments: dict) -> None:
        if name == "click":
            self.task.click(arguments["x"], arguments["y"], self.now)
        correction = getattr(self.task, "correction", None)
        if correction:
            self.task.correction = None
            await self.live.set_goal(correction)


async def play(task: Task, server: str, model: str) -> dict:
    log = []
    async with connect(
        f"{server}/v1/realtime?{urlencode({'model': model, 'app': 'browser'})}", max_size=None
    ) as socket:
        browser = DrawnBrowser(task)
        live = browser.live = Live(
            browser, socket, None, lambda line: log.append((round(browser.now, 2), line))
        )
        await live.set_goal(task.goal)
        showing = asyncio.create_task(live.show_forever())
        answering = asyncio.create_task(live.answer_until_done())
        while not task.outcome and browser.now < task.limit:
            await asyncio.wait({showing, answering}, timeout=0.05, return_when=asyncio.FIRST_COMPLETED)
            if showing.done():
                showing.result()
            if answering.done() and not task.outcome:
                answering.result()
                task.end("said done too early")
        for job in (showing, answering):
            job.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.gather(showing, answering, return_exceptions=True)
    return {
        "outcome": task.outcome or "ran out of time",
        "seconds": round(browser.now, 2),
        "session": live.session_id,
        "presses": task.presses,
        "log": log,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("services", nargs="+", metavar="NAME=URL")
    parser.add_argument("--model", default="qwen3.5-9b")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--first-seed", type=int, default=0, help="a new start gives new variations")
    parser.add_argument("--tasks", help="comma-separated names, such as Watch,LongWatch")
    parser.add_argument("--out", default="trimming.jsonl")
    args = parser.parse_args()
    services = [s.split("=", 1) for s in args.services]
    chosen = [t for t in TASKS if not args.tasks or t.__name__ in args.tasks.split(",")]

    passed, played = defaultdict(int), defaultdict(int)
    with open(args.out, "w") as out:  # noqa: ASYNC230
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            for i, kind in enumerate(chosen):
                order = services if (seed + i) % 2 == 0 else services[::-1]
                for name, server in order:
                    result = await play(kind(seed), server, args.model)
                    out.write(
                        json.dumps({"service": name, "task": kind.__name__, "seed": seed, **result}) + "\n"
                    )
                    out.flush()
                    group = {LongWatch: "long watches", Remember: "memory tasks"}.get(kind, "short tasks")
                    played[name, group] += 1
                    passed[name, group] += result["outcome"] == "pass"
                    print(
                        f"{kind.__name__:10}{seed:3} {name:10}{result['seconds']:6.1f} s  {result['outcome']}",
                        flush=True,
                    )
    for (name, group), count in sorted(played.items()):
        print(f"{name}: {passed[name, group]} of {count} {group}")


if __name__ == "__main__":
    asyncio.run(main())
