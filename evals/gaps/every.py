"""Runs every agent with every model, several at a time, and goes on where it was when it is started again.

    python openrouter.py --most 60 --spent spent.jsonl
    python every.py --agents-named buadive terppilot --out runs

The basic job comes first. Pairs that never do half of it are done then: they get 0 everywhere. Who moves nothing in three
sessions doesn't get the other two. One hour-long session waits most
of the time, so those have lanes of their own. BUA Dive hears with the processor, so its short tests come last, one at a time.
When a file called `enough` appears in the folder of the runs, the pairs that have begun are finished and no other starts.
"""

import argparse
import json
import queue
import subprocess
import sys
import threading
from pathlib import Path

from openrouter import MODELS
from run import AGENTS, PARTS
from score import does, read

HERE = Path(__file__).parent.resolve()
ALONE = ("buadive",)
LEAD = 3  # pairs that the short tests may be ahead of the long ones, or behind. So what runs out of money is whole pairs


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--agents", nargs="+", choices=AGENTS, default=AGENTS)
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--agents-named", nargs="*", default=[], help="who gets the page whose buttons have names")
    p.add_argument(
        "--basic",
        type=Path,
        help="which pairs do the basic job, from a run elsewhere: {pair: true or false}, or short for all but the hour",
    )
    p.add_argument("--only-basic", action="store_true", help="nothing but the basic job")
    p.add_argument("--at", default="http://127.0.0.1:8300")
    p.add_argument("--lanes", type=int, default=2)
    p.add_argument("--long-lanes", type=int, default=2)
    p.add_argument("--out", type=Path, default=Path("runs"))
    a = p.parse_args()
    short, long, alone = queue.Queue(), queue.Queue(), queue.Queue()

    def lanes_of(agent: str) -> queue.Queue:
        return alone if agent in ALONE else short

    begun, started, turn = set(), {"short": 0, "long": 0}, threading.Condition()

    def may(agent: str, model: str, parts) -> bool:
        """Waits until the other half of the tests has come as far. False if this pair is not to begin any more."""
        mine, other = ("long", "short") if parts == ["long"] else ("short", "long")
        with turn:
            if agent not in ALONE and parts != ["plain"]:
                turn.wait_for(lambda: started[mine] - started[other] < LEAD)
                started[mine] += 1
                turn.notify_all()
            if (agent, model) not in begun and (a.out / "enough").exists():
                return False
            begun.add((agent, model))
            return True

    def run(lane: int, agent: str, model: str, parts, sessions: int):
        command = [sys.executable, HERE / "run.py", agent, "--model", model, "--at", a.at, "--out", a.out]
        command += [
            "--parts",
            *parts,
            "--sessions",
            sessions,
            "--display",
            60 + lane,
            "--port",
            9400 + 10 * lane,
        ]
        command += ["--named"] * (agent in a.agents_named)
        subprocess.run([str(c) for c in command], cwd=HERE, check=False)

    def tests(agent: str, model: str):
        # "Nice, keep going" is in no score
        lanes_of(agent).put(
            (agent, model, [q for q in PARTS if q not in ("plain", "change-control", "long")], 5)
        )
        if known.get(f"{agent}-{model}") != "short":
            long.put((agent, model, ["long"], 1))

    def lane(number: int, jobs: queue.Queue):
        while (job := jobs.get()) is not None:
            agent, model, parts, sessions = job
            if not may(agent, model, parts):
                jobs.task_done()
                continue
            run(number, agent, model, parts, sessions)
            pair = a.out / f"{agent}-{model}"
            if parts == ["plain"] and any(r["files"] for r in read(pair / "plain")):
                run(number, agent, model, parts, 5)
            if parts == ["plain"] and not a.only_basic and does(read(pair / "plain")):
                tests(agent, model)
            jobs.task_done()

    a.out = a.out.resolve()
    known = json.loads(a.basic.read_text()) if a.basic else {}
    # Those that run alone come last in the long lanes too
    for model, agent in sorted(
        ((m, g) for m in a.models for g in a.agents), key=lambda pair: pair[1] in ALONE
    ):
        if (name := f"{agent}-{model}") not in known:
            lanes_of(agent).put((agent, model, ["plain"], 3))
        elif known[name]:
            tests(agent, model)
    for n in range(a.lanes + a.long_lanes):
        threading.Thread(target=lane, args=(n, short if n < a.lanes else long), daemon=True).start()
    short.join()
    threading.Thread(target=lane, args=(a.lanes + a.long_lanes, alone), daemon=True).start()
    alone.join()
    long.join()


if __name__ == "__main__":
    main()
