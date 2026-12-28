"""Whether a session goes on when llama.cpp has no room left for its next picture, because of another session.

    llama-server ... --ctx-size 14336 --parallel 2 --kv-unified
    python evals/crowded.py http://127.0.0.1:8106 --rounds 5

In the middle of a session with pictures, it puts another prompt beside it, so long that no picture fits any more.
A round is good if the session then makes all its presses.
"""

import argparse
import asyncio
import json
import tempfile
import time
from pathlib import Path

import httpx
from steps import Pages

import openpersist
from openpersist.server.app import Service
from openpersist.server.engine import ENGINES
from openpersist.server.store import FileStore

LEFT = 120  # tokens that stay free: enough for the result of a call, but not for a picture


class Crowded(Pages):
    def __init__(self, seed: int, url: str, after: int):
        super().__init__(seed)
        self.url, self.after, self.filled, self.waited = url, after, {}, 0.0

    def tools(self):
        [press] = super().tools()

        async def click(x: int, y: int):
            """Click at this place."""
            said = await press(x, y)
            if self.steps == self.after:
                self.filled = await fill(self.url)
                self.waited = -time.monotonic()
            elif self.steps == self.after + 1:
                self.waited += time.monotonic()
            return said

        return [click]


async def fill(url: str) -> dict:
    async with httpx.AsyncClient(base_url=url, timeout=600, trust_env=False) as http:

        async def slots() -> list[dict]:
            return (await http.get("/slots")).json()

        while any(slot["is_processing"] for slot in await slots()):
            await asyncio.sleep(0.05)
        before = await slots()
        live = max(slot.get("n_prompt_tokens") or 0 for slot in before)
        words = " ".join(f"other{i}" for i in range(before[0]["n_ctx"]))
        tokens = (await http.post("/tokenize", json={"content": words})).json()["tokens"]
        other = tokens[: before[0]["n_ctx"] - live - LEFT]
        r = await http.post("/completion", json={"prompt": other, "n_predict": 0, "cache_prompt": False})
        after = [slot.get("n_prompt_tokens") or 0 for slot in await slots()]
        return {"status": r.status_code, "live": live, "other": len(other), "slots": after}


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("url", help="of llama.cpp")
    p.add_argument("--model", default="model")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--after", type=int, default=3, help="presses before there is no more room")
    p.add_argument("--seconds", type=float, default=60, help="that a round may take")
    p.add_argument("--silence", type=float, help="seconds to wait for a slow model")
    a = p.parse_args()
    good = 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for seed in range(a.rounds):
            engine = ENGINES["llama.cpp"](a.url, a.model)
            engine.hears = False
            engine.silence = a.silence or engine.silence
            store = FileStore(Path(folder) / f"{seed}.db")
            await store.open()
            task, error = Crowded(seed, a.url, a.after), ""
            async with Service([engine], store).serve("127.0.0.1", 0) as server:
                address = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                try:
                    async with (
                        asyncio.timeout(a.seconds),
                        openpersist.connect(
                            server=address,
                            instructions=task.instructions,
                            tools=task.tools(),
                            pause=None,
                            one_at_a_time=True,
                        ) as live,
                    ):

                        async def picture(task=task):
                            return task.picture()

                        live.watch(picture)
                        asking = asyncio.create_task(live.ask(task.asks))
                        over = asyncio.create_task(task.over.wait())
                        await asyncio.wait({asking, over}, return_when=asyncio.FIRST_COMPLETED)
                        over.cancel()
                        if asking.done():
                            asking.result()
                        asking.cancel()
                except (TimeoutError, openpersist.SessionError) as e:
                    error = repr(e)
            await engine.close()
            await store.close()
            good += task.over.is_set()
            row = {"seed": seed, "went on": task.over.is_set(), "presses": task.steps, "error": error}
            row |= {"next press after": round(task.waited, 2) if task.waited > 0 else None}
            print(json.dumps(row | task.filled), flush=True)
    print(f"{good} of {a.rounds} sessions went on", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
