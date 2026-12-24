"""Does a session survive a crash? Kills the session service again and again while a session is working.

    python evals/crash.py ws://127.0.0.1:8080

The model presses numbered buttons, one after another, each in a new place. The client connects again by itself.
Every press is counted, so a press that is carried out twice shows. Run it from the folder with compose.yml.
"""

import argparse
import asyncio
import io
import os
import random
import statistics
import sys
import time

from PIL import Image, ImageDraw, ImageFont

from openpersist.client import live

WIDTH, HEIGHT = 1280, 736
BUTTON = (240, 110)
GOAL = (
    "Press the button on the screen. A new one with the next number then appears somewhere else; press that "
    "too, and so on. Press each button once. This never ends."
)


class Buttons:
    """Stands in for `openpersist.client.browser.Browser`."""

    def __init__(self):
        self.presses: list[tuple[float, bool]] = []  # when, and whether it hit the button
        self.number = 0
        self.move()

    def move(self) -> None:
        self.number += 1
        self.x = random.randrange(40, WIDTH - BUTTON[0] - 40)
        self.y = random.randrange(120, HEIGHT - BUTTON[1] - 40)

    async def picture(self) -> bytes:
        image = Image.new("RGB", (WIDTH, HEIGHT), "white")
        d = ImageDraw.Draw(image)
        font = ImageFont.load_default(36)
        d.text((40, 30), f"Buttons pressed: {self.number - 1}", fill="black", font=font)
        d.rectangle([self.x, self.y, self.x + BUTTON[0], self.y + BUTTON[1]], fill="#1f5fbf")
        d.text((self.x + 40, self.y + 32), f"Button {self.number}", fill="white", font=font)
        out = io.BytesIO()
        image.save(out, "JPEG", quality=85)
        return out.getvalue()

    async def risk(self, name: str, arguments: dict) -> None:
        return None

    async def act(self, name: str, arguments: dict) -> None:
        if name != "click":
            return
        x, y = arguments["x"] * WIDTH / 1000, arguments["y"] * HEIGHT / 1000
        hit = self.x <= x <= self.x + BUTTON[0] and self.y <= y <= self.y + BUTTON[1]
        self.presses.append((time.monotonic(), hit))
        if hit:
            self.move()


async def crash(command: str) -> None:
    process = await asyncio.create_subprocess_shell(
        command, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
    )
    if await process.wait():
        raise RuntimeError(f"failed: {command}")


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("server")
    p.add_argument("--model", default="qwen3.5-9b")
    p.add_argument("--times", type=int, default=20)
    p.add_argument("--patience", type=float, default=60, help="seconds without a hit before giving up")
    p.add_argument("--kill", default="docker compose kill sessions")
    p.add_argument("--start", default="docker compose start sessions")
    a = p.parse_args()

    screen, waits = Buttons(), []
    key = os.environ.get("OPENPERSIST_KEY")
    running = asyncio.create_task(
        live.run(screen, GOAL, a.server, a.model, None, lambda text: print(" ", text, flush=True), key=key)
    )

    async def next_press(after: float) -> float:
        give_up_at = time.monotonic() + a.patience
        while not any(at > after and hit for at, hit in screen.presses):
            if running.done():
                running.result()
                raise RuntimeError("the model stopped by itself")
            if time.monotonic() > give_up_at:
                running.cancel()
                sys.exit(
                    f"stuck: no hit for {a.patience:.0f} s after {len(waits)} crashes; "
                    f"button {screen.number} is at pixel ({screen.x}, {screen.y})"
                )
            await asyncio.sleep(0.02)
        return next(at for at, hit in screen.presses if at > after and hit)

    await next_press(0)
    for i in range(a.times):
        await asyncio.sleep(random.uniform(2, 5))
        await crash(a.kill)
        down = time.monotonic()
        await crash(a.start)
        up = time.monotonic()
        back = await next_press(up)
        waits.append(back - down)
        print(f"crash {i + 1}: next press after {back - down:.1f} s, {back - up:.1f} s of it once started")
    running.cancel()
    await asyncio.gather(running, return_exceptions=True)

    missed = sum(not hit for _, hit in screen.presses)
    print(f"{len(waits)} crashes survived in one session, with {len(screen.presses)} presses")
    print(f"next press after: median {statistics.median(waits):.1f} s, worst {max(waits):.1f} s")
    print(f"presses that hit no button, such as a repeat: {missed}")


if __name__ == "__main__":
    asyncio.run(main())
