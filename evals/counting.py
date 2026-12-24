"""Does a session survive a restart of a hosted service? A model counts by calling a function while you restart it.

    python evals/counting.py ws://127.0.0.1:8080 --model qwen3.5-9b --restart "docker compose restart sessions" --times 3

Each number must be counted exactly once and in order, however often the connection breaks. The key comes from
OPENPERSIST_KEY. The restart command may come back before or after the service is up again; both are fine.
"""

import argparse
import asyncio
import itertools
import sys
import time

import openpersist

GOAL = (
    "Count upwards from 1 with your count tool, one number per call. "
    "After each result, call it with the next number. Never stop and never write anything."
)


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("server")
    p.add_argument("--model", default="gemma-4-12b")
    p.add_argument(
        "--restart", help="a command that restarts the service; without it, only counting is measured"
    )
    p.add_argument("--times", type=int, default=3)
    p.add_argument(
        "--between", type=float, default=15, help="seconds of counting before and after each restart"
    )
    p.add_argument("--patience", type=float, default=180, help="seconds for a restart to finish")
    a = p.parse_args()
    counted: list[tuple[float, int]] = []

    async def count(number: int) -> str:
        """Counts one number."""
        counted.append((time.monotonic(), number))
        return f"{number} is counted."

    async def watch_events(live) -> None:
        async for event in live:
            if event["type"] == "error":
                print("  the server says:", event["error"]["message"], flush=True)

    async with openpersist.connect(a.model, server=a.server, tools=[count], instructions=GOAL) as live:
        watching = asyncio.create_task(watch_events(live))
        await live.say("Start counting.")
        await asyncio.sleep(a.between)
        for i in range(a.times if a.restart else 0):
            before, started = len(counted), time.monotonic()
            process = await asyncio.create_subprocess_shell(a.restart)
            if await asyncio.wait_for(process.wait(), a.patience):
                sys.exit("the restart command failed")
            print(f"restart {i + 1}: the command took {time.monotonic() - started:.1f} s", flush=True)
            await asyncio.sleep(a.between)
            times = [at for at, _ in counted[max(0, before - 1) :]] + [time.monotonic()]
            if len(counted) == before:
                sys.exit(f"the model counted no further than {before}, so this says nothing about restarts")
            gap = max(later - earlier for earlier, later in itertools.pairwise(times))
            print(f"restart {i + 1}: longest pause in the counting {gap:.1f} s", flush=True)
        watching.cancel()
        print(f"session {live.id}")

    numbers = [number for _, number in counted]
    seconds = counted[-1][0] - counted[0][0] if len(counted) > 1 else 0
    print(f"counted to {len(numbers)} in {seconds:.0f} s")
    if numbers != list(range(1, len(numbers) + 1)):
        odd = [(i + 1, n) for i, n in enumerate(numbers) if n != i + 1]
        sys.exit(f"WRONG: a number is missing, doubled or out of order; first (expected, counted): {odd[:5]}")
    print("every number exactly once and in order")


if __name__ == "__main__":
    asyncio.run(main())
