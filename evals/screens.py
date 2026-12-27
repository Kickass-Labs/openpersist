"""Records real apps for `again.py`: their screen 5 times a second, and what the page itself says is so on each.

    pip install jupyterlab locust
    python evals/screens.py recordings              # three minutes for each
    python evals/again.py --recordings recordings

- error:  a cell in JupyterLab is run again and again. It ends with a ValueError, a KeyError or neither
- dialog: "Restart Kernel?" is opened in JupyterLab, and dialogs that are like it
- load:   a load test in Locust is started and stopped, while its numbers change

Everything runs on this computer, in a scratch folder and a browser that nobody sees. Locust only calls that JupyterLab.
"""

import argparse
import asyncio
import json
import os
import random
import re
import socket
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.async_api import async_playwright

FPS = 5
CELL = """import time, random
time.sleep(1.5)
k = random.random()
if k < .4: raise ValueError('no data for March')
if k < .7: raise KeyError('no data for March')
print('report written')"""
USERS = """from locust import HttpUser, constant, task
class Shopper(HttpUser):
    wait_time = constant(0.5)
    @task(3)
    def front(self): self.client.get("/api")
    @task
    def cart(self): self.client.get("/cart")
"""
LOOKS_LIKE_IT = ["^Restart Kernel…$", "^Shut Down Kernel$", "^Restart Kernel and Clear Outputs"]


async def error(page) -> None:
    await page.locator(".jp-CodeCell").first.click()
    await page.keyboard.press("Control+Enter")
    await asyncio.sleep(random.uniform(4.5, 6))


async def dialog(page) -> None:
    await page.locator(".jp-CodeCell").first.click()
    await page.keyboard.press("Control+Enter")
    await asyncio.sleep(random.uniform(2.5, 3.5))
    for item in [*random.sample(LOOKS_LIKE_IT, 2), LOOKS_LIKE_IT[0]]:
        await page.locator("text=Kernel").first.click()
        await page.locator(".lm-Menu-itemLabel", has_text=re.compile(item)).first.click()
        await asyncio.sleep(1.6)
        await page.keyboard.press("Escape")
        await asyncio.sleep(1.4)


async def load(page) -> None:
    def button(name: str):
        return page.locator("button", has_text=re.compile(name, re.IGNORECASE))

    if await button("^new$").count():
        await button("^new$").first.click()
    await button("^start").last.click()
    await asyncio.sleep(3.5)
    await button("^stop$").first.click()
    await asyncio.sleep(random.uniform(3, 5))


SCENES = {  # what is done, how often, what is asked, and how the page tells
    "error": (
        error,
        18,
        "The notebook shows a ValueError.",
        "/ValueError: no/.test(document.querySelector('.jp-NotebookPanel').innerText)",
    ),
    "dialog": (
        dialog,
        9,
        "A dialog box with the title Restart Kernel? is open.",
        "document.querySelector('.jp-Dialog-header')?.innerText.trim() === 'Restart Kernel?'",
    ),
    "load": (
        load,
        12,
        "The status at the top is RUNNING.",
        "/Status\\s+RUNNING/i.test(document.body.innerText)",
    ),
}


async def answers(url: str) -> None:
    for _ in range(240):
        try:
            await asyncio.to_thread(lambda: urllib.request.urlopen(url).read())
            return
        except OSError:
            await asyncio.sleep(0.25)
    raise SystemExit(f"{url} did not start")


async def record(browser, scene: str, url: str, to: Path) -> None:
    act, rounds, what, so = SCENES[scene]
    page = await browser.new_page(viewport={"width": 1280, "height": 720})
    await page.goto(url)
    await asyncio.sleep(8)

    async def play() -> None:
        for _ in range(rounds):
            await act(page)

    to.mkdir(parents=True, exist_ok=True)
    playing, truth, began = asyncio.create_task(play()), [], time.monotonic()
    while not playing.done():
        await asyncio.sleep(max(0, began + len(truth) / FPS - time.monotonic()))
        (to / f"{len(truth):04}.jpg").write_bytes(await page.screenshot(type="jpeg", quality=80, scale="css"))
        truth.append(bool(await page.evaluate(so)))
    playing.result()
    (to / "so.json").write_text(json.dumps({"what": what, "so": truth}))
    print(scene, len(truth), "pictures", "".join("Y" if so else "." for so in truth))


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("to", type=Path)
    a = p.parse_args()
    ports = []
    for _ in range(2):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            ports.append(s.getsockname()[1])
    lab, locust = (f"http://127.0.0.1:{port}" for port in ports)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        home = Path(folder)
        cells = [
            {"cell_type": "code", "id": f"c{i}", "metadata": {}, "source": source, "outputs": []}
            | {"execution_count": None}
            for i, source in enumerate([CELL, "sum(range(100))"])
        ]
        kernel = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}
        for scene in ("error", "dialog"):
            book = {"cells": cells, "metadata": kernel, "nbformat": 4, "nbformat_minor": 5}
            (home / f"{scene}.ipynb").write_text(json.dumps(book))
        (home / "locustfile.py").write_text(USERS)
        own = ("JUPYTER_CONFIG_DIR", "JUPYTER_DATA_DIR", "JUPYTER_RUNTIME_DIR", "IPYTHONDIR")
        own += ("JUPYTERLAB_SETTINGS_DIR", "JUPYTERLAB_WORKSPACES_DIR")
        options = {
            "cwd": home,
            "env": os.environ | {name: str(home / ".own" / name) for name in own},
            "stdout": asyncio.subprocess.DEVNULL,
            "stderr": asyncio.subprocess.DEVNULL,
        }
        programs = [
            await asyncio.create_subprocess_exec(*(sys.executable, "-m", *command), **options)
            for command in (
                ["jupyterlab", "--no-browser", "--ip=127.0.0.1", f"--port={ports[0]}", "--allow-root"]
                + ["--IdentityProvider.token=", f"--ServerApp.root_dir={home}"],
                ["locust", "--host", lab, "--web-host", "127.0.0.1", "--web-port", str(ports[1])],
            )
        ]
        try:
            await asyncio.gather(answers(f"{lab}/api"), answers(locust))
            async with async_playwright() as playwright:
                browser = await playwright.chromium.launch()
                urls = {s: f"{lab}/lab/workspaces/{s}/tree/{s}.ipynb" for s in ("error", "dialog")}
                urls["load"] = locust
                await asyncio.gather(*(record(browser, s, url, a.to / s) for s, url in urls.items()))
        finally:
            for program in programs:
                program.terminate()
            await asyncio.gather(*(program.wait() for program in programs))


if __name__ == "__main__":
    asyncio.run(main())
