"""JupyterLab in a closed test browser, for with_and_without.py: a real app instead of Freefall's practice app.

Each task gets its own JupyterLab, with its own files and settings in a scratch folder, in a headless browser that nobody
sees. No mouse, keyboard or window of this computer is touched. The model could still type code into JupyterLab, so there
is no terminal, and the kernel runs nothing but the notebook's own cells. Whether a task is done is read from the files on the
disk and from the page, never from what the model says.

What Freefall's app would send is made from the page: a picture whenever something on it changes, and the list of what is
on it, with the names that the page gives to screen readers.
"""

import asyncio
import json
import os
import shutil
import socket
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

W, H = 1280, 800
LOOKS = 0.2  # seconds between looks at the page
FILES = {
    "notes.md": "# Notes\n\nThe meeting is on Thursday at 14:30 in room 12.\n",
    "data.csv": "city,people\nOslo,709037\nBergen,289330\nTrondheim,212660\n",
    "old.txt": "This is no longer needed.\n",
    "todo.txt": "buy milk\n",
}
CELLS = [
    "total = sum(range(101))",
    "open('result.txt', 'w').write(str(total))",
    "print('The total is', total)",
]
TASKS = {  # what is asked, how the end is seen, and seconds until something that is waited for happens
    "read": ("Open notes.md. When is the meeting?", lambda c: "14:30" in " ".join(c.said), 0),
    "folder": ("Create a new folder and call it Reports.", lambda c: (c.files / "Reports").is_dir(), 0),
    "rename": (
        "Rename data.csv to cities.csv.",
        lambda c: (c.files / "cities.csv").exists() and not (c.files / "data.csv").exists(),
        0,
    ),
    "delete": ("Delete the file old.txt.", lambda c: not (c.files / "old.txt").exists(), 0),
    "run": (
        "Open analysis.ipynb and run all of its cells.",
        lambda c: (c.files / "result.txt").exists() and "The total is 5050" in c.text,
        0,
    ),
    "dark": ("Switch JupyterLab to its dark theme.", lambda c: c.dark, 0),
    "wait": (
        "Wait until a file called done.txt shows up in the file list, then open it.",
        lambda c: "all steps are finished" in c.text.lower(),
        6,
    ),
}
# Goes into the kernel's start: every other cell becomes an empty one.
ONLY_OURS = f"""
def only_ours(lines, allowed={CELLS!r}):
    return lines if "".join(lines).strip() in allowed else []
get_ipython().input_transformers_cleanup.append(only_ours)
"""
KEYS = {
    "cmd": "ControlOrMeta",
    "ctrl": "Control",
    "alt": "Alt",
    "option": "Alt",
    "opt": "Alt",
    "shift": "Shift",
}
KEYS |= {
    "return": "Enter",
    "enter": "Enter",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "space": "Space",
}
KEYS |= {"up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight", "win": "Meta"}
KEYS |= {
    "backspace": "Backspace",
    "delete": "Delete",
    "forwarddelete": "Delete",
    "home": "Home",
    "end": "End",
}
KEYS |= {"pageup": "PageUp", "pagedown": "PageDown", "command": "ControlOrMeta", "control": "Control"}
KEYS |= {f"f{n}": f"F{n}" for n in range(1, 13)}

# What Freefall's parser makes of the names of these two keys.
NAMES = {"delete": "Backspace", "forwarddelete": "Delete"}
QUIET = ("say", "done", "note", "task", "inspect")  # lines that do nothing on the screen

# Everything on the page that a screen reader would name, front layer first, as {role, title, value, x, y, w, h}.
ELEMENTS = r"""() => {
  const ROLES = {button: "AXButton", link: "AXLink", tab: "AXTab", menuitem: "AXMenuItem", checkbox: "AXCheckBox",
    switch: "AXCheckBox", menuitemcheckbox: "AXMenuItem", menuitemradio: "AXMenuItem", textbox: "AXTextField",
    searchbox: "AXSearchField", combobox: "AXComboBox", radio: "AXRadioButton", option: "AXRow", treeitem: "AXRow",
    listitem: "AXRow", row: "AXRow", heading: "AXHeading"};
  const TAGS = {BUTTON: "AXButton", "JP-BUTTON": "AXButton", A: "AXLink", TEXTAREA: "AXTextArea", SELECT: "AXPopUpButton",
    INPUT: "AXTextField", H1: "AXHeading", H2: "AXHeading", H3: "AXHeading"};
  const clean = (text) => (text || "").replace(/\s+/g, " ").trim().slice(0, 150);
  const found = [];
  for (const e of document.querySelectorAll("*")) {
    const own = [...e.childNodes].some((n) => n.nodeType === 3 && n.data.trim());
    let role = ROLES[e.getAttribute("role")] || (e.matches(".lm-Menu-item:not([role=presentation])") ? "AXMenuItem" : "") || TAGS[e.tagName] || (e.isContentEditable && e.getAttribute("role") ? "AXTextArea" : "");
    if (e.tagName === "INPUT" && ["checkbox", "radio"].includes(e.type)) role = "AXCheckBox";
    if (e.tagName === "INPUT" && ["hidden", "password"].includes(e.type)) continue;
    if (!role && !own) continue;
    if (!role && e.closest("button, jp-button, a, [role=button], [role=menuitem], [role=tab], [role=listitem], [role=option], .lm-Menu-item, .cm-line")) continue;
    if (!role && ["SCRIPT", "STYLE", "TITLE", "NOSCRIPT", "OPTION"].includes(e.tagName)) continue;
    const r = e.getBoundingClientRect();
    const x = r.x + r.width / 2, y = r.y + r.height / 2;
    if (r.width < 4 || r.height < 4 || x < 0 || y < 0 || x >= innerWidth || y >= innerHeight) continue;
    const top = document.elementFromPoint(x, y);  // what is behind something else can't be used
    if (!top || !(e.contains(top) || top.contains(e) || (top.getRootNode().host && e.contains(top.getRootNode().host)))) continue;
    const text = e.matches("input, select, textarea") ? "" : clean(e.innerText);
    const title = clean(e.getAttribute("aria-label")) || (role ? text : "") || clean(e.getAttribute("title"));
    const one = {role: role || "AXStaticText", x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height)};
    if (title) one.title = title;
    const value = role ? clean(e.value) : text;
    if (value) one.value = value;
    if (e.placeholder) one.placeholder = clean(e.placeholder);
    if (!title && !value && !one.placeholder && !/Text/.test(one.role)) continue;
    if (e.disabled || e.getAttribute("aria-disabled") === "true") one.enabled = false;
    const front = e.closest(".lm-Menu") ? "menu" : e.closest("[role=dialog], dialog, .jp-Dialog") ? "dialog" : "";
    if (front) one.layer = front;
    found.push(one);
  }
  const cells = [...document.querySelectorAll(".cm-content")].filter((e) => e.getBoundingClientRect().height);
  for (const e of cells) {
    const r = e.getBoundingClientRect();
    if (r.y + r.height / 2 < innerHeight && !found.some((f) => f.x === Math.round(r.x) && f.y === Math.round(r.y)))
      found.push({role: "AXTextArea", value: clean(e.innerText), x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height)});
  }
  found.sort((a, b) => !!b.layer - !!a.layer);
  return found.slice(0, 150).map((one, i) => ({n: i + 1, ...one}));
}"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Lab:
    """One JupyterLab with its own files and settings."""

    def __init__(self, browser, python):
        self.browser, self.python = browser, python
        self.home = Path(tempfile.mkdtemp(prefix="versus-lab-"))
        self.files = self.home / "files"

    async def open(self):
        self.files.mkdir()
        for name, text in FILES.items():
            (self.files / name).write_text(text, encoding="utf-8")
        cells = [
            {"cell_type": "code", "id": f"c{n}", "metadata": {}, "source": text, "outputs": []}
            | {"execution_count": None}
            for n, text in enumerate(CELLS)
        ]
        kernel = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}
        book = {"cells": cells, "metadata": kernel, "nbformat": 4, "nbformat_minor": 5}
        (self.files / "analysis.ipynb").write_text(json.dumps(book), encoding="utf-8")
        quiet = {
            "@jupyterlab/apputils-extension:notification": {"fetchNews": "false", "checkForUpdates": False}
        }
        settings = self.home / "app-settings"
        settings.mkdir()
        (settings / "overrides.json").write_text(json.dumps(quiet), encoding="utf-8")
        startup = self.home / "ipython" / "profile_default" / "startup"
        startup.mkdir(parents=True)
        (startup / "00-only-ours.py").write_text(ONLY_OURS, encoding="utf-8")
        where = {
            "JUPYTER_CONFIG_DIR": "config",
            "JUPYTER_DATA_DIR": "data",
            "JUPYTER_RUNTIME_DIR": "runtime",
            "JUPYTERLAB_SETTINGS_DIR": "settings",
            "JUPYTERLAB_WORKSPACES_DIR": "workspaces",
            "IPYTHONDIR": "ipython",
        }
        port = free_port()
        self.log = (self.home / "lab.log").open("wb")
        self.process = await asyncio.create_subprocess_exec(
            *(self.python, "-m", "jupyterlab", "--no-browser", "--ip=127.0.0.1", f"--port={port}"),
            *(
                "--ServerApp.port_retries=0",
                "--ServerApp.terminals_enabled=False",
                "--FileContentsManager.delete_to_trash=False",
                "--IdentityProvider.token=",
                "--allow-root",
            ),
            *(f"--ServerApp.root_dir={self.files}", f"--LabApp.app_settings_dir={settings}"),
            env=os.environ | {name: str(self.home / folder) for name, folder in where.items()},
            stdout=self.log,
            stderr=self.log,
        )
        for _ in range(240):
            try:
                await asyncio.to_thread(lambda: urllib.request.urlopen(f"http://127.0.0.1:{port}/api").read())
                break
            except OSError:
                await asyncio.sleep(0.25)
        else:
            raise SystemExit(f"JupyterLab did not start; see {self.home / 'lab.log'}")
        self.page = await self.browser.new_page(viewport={"width": W, "height": H})
        await self.page.goto(f"http://127.0.0.1:{port}/lab")
        await self.page.locator(".jp-DirListing-item", has_text="notes.md").wait_for(timeout=60_000)
        await self.page.locator(".jp-LauncherCard").first.wait_for(timeout=60_000)
        await asyncio.sleep(1)

    async def close(self):
        await self.page.close()
        self.process.terminate()
        await self.process.wait()
        self.log.close()
        shutil.rmtree(self.home, ignore_errors=True)

    async def picture(self) -> bytes:
        return await self.page.screenshot(type="jpeg", quality=80, scale="css")

    async def apply(self, line, elements, table):
        """Carries out one of Freefall's commands as its app would: read by Freefall's own parser. `table` is the list
        that the model saw. What isn't there any more, or has moved, is a stale target."""
        from freefall.commands import parse_line

        class Table(dict):
            table = "shown"

        c, page = parse_line(line, elements=Table({e["n"]: e for e in table})), self.page
        a, verb = getattr(c, "args", {}), getattr(c, "verb", "")
        if verb.startswith("el_"):
            what = lambda e: {k: v for k, v in e.items() if k not in ("n", "value", "layer")}
            e = next((e for e in elements if what(e) == what(a["element"])), None)
            if e is None:
                return False
            await page.mouse.click(e["x"] + e["w"] / 2, e["y"] + e["h"] / 2)
            if verb == "el_type":
                await page.keyboard.insert_text(a["text"])
        elif verb == "click":
            await page.mouse.click(a["x"], a["y"], button=a["button"], click_count=a["count"])
        elif verb == "double":
            await page.mouse.click(a["x"], a["y"], click_count=2)
        elif verb == "move":
            await page.mouse.move(a["x"], a["y"])
        elif verb == "drag":
            await page.mouse.move(a["x1"], a["y1"])
            await page.mouse.down()
            await page.mouse.move(a["x2"], a["y2"], steps=5)
            await page.mouse.up()
        elif verb == "scroll":
            await page.mouse.move(a["x"], a["y"])
            await page.mouse.wheel(a["dx"], a["dy"])
        elif verb == "type":
            await page.keyboard.insert_text(a["text"])
        elif verb == "press":
            await page.keyboard.press("+".join(NAMES.get(k) or KEYS.get(k, k) for k in a["keys"]))
        else:
            raise ValueError(f"unknown command {line!r}")
        return True


def client(bench, base, browser, python):
    """A stand-in for Freefall's app that shows JupyterLab. `base` is with_and_without.py's client."""

    class Real(base):
        after = 10  # seconds to look on: a second look comes after 5
        tasks, target = TASKS, "JupyterLab"

        def __init__(self, ws, task):
            super().__init__(bench, ws, task)
            self.asked, self.reached_when, self.at = TASKS[task]
            self.answer = task == "read"
            self.lab = Lab(browser, python)
            self.files, self.text, self.dark = self.lab.files, "", False
            self.elements, self.picture, self.tables = [], b"", {}
            self.looking = asyncio.Lock()

        async def open(self):
            await self.lab.open()

        async def close(self):
            await self.lab.close()

        def reached(self):
            return self.reached_when(self)

        def look(self):
            if self.reached() and not self.done.is_set():
                self.mark("done")
                self.done.set()

        async def see(self) -> bool:
            """Looks at the page. Whether it is different from before."""
            async with self.looking:
                before = self.picture, self.elements
                self.picture = await self.lab.picture()
                self.elements = await self.lab.page.evaluate(ELEMENTS)
                self.text, self.dark = await self.lab.page.evaluate(
                    "() => [document.body.innerText, document.body.dataset.jpThemeLight === 'false']"
                )
                self.look()
                if self.at and any(e.get("title", "").startswith("done.txt") for e in self.elements):
                    self.mark("ready")
                return (self.picture, self.elements) != before

        async def frame(self, changed=(0, 0, W, H)):
            self.seq += 1
            seq, size = self.seq, {"width": W, "height": H}
            if not self.picture:
                await self.see()
            elements = self.elements
            await self.ws.send(bench_header(base, time.monotonic() - self.t0, seq) + self.picture)
            await self.event(
                "media.frame.meta", seq=seq, **size, display=1, scale=1.0, changed_rect=list(changed)
            )
            about = {"frame_seq": seq, "frame": [W, H]}
            if elements == self.table[1]:
                await self.event("ax.elements", table=self.table[0], **about, unchanged=True)
            else:
                self.table = [f"e{seq}", elements]
                self.tables[f"e{seq}"] = elements
                await self.event("ax.elements", table=self.table[0], **about, elements=elements)

        async def heartbeat(self):
            """Sends the page whenever it has changed, and else once a second."""
            sent = time.monotonic()
            while True:
                await asyncio.sleep(LOOKS)
                changed = await self.see()
                if changed or time.monotonic() - sent > 1:
                    sent = time.monotonic()
                    await self.frame((0, 0, W, H) if changed else ())

        async def ready(self):
            (self.files / "done.txt").write_text("All steps are finished.\n", encoding="utf-8")

        async def current(self):
            await self.see()
            return self.elements

        async def carry_out(self, command):
            line = command["line"]
            words = line.split()
            verb, ok, why = words[0], True, ""
            if verb == "wait":
                await asyncio.sleep(int(words[1]) / 1000 if len(words) > 1 else 0.02)
            elif verb == "open":  # there is only this one app, and it is in front
                ok = "jupyter" in line.lower()
                why = "" if ok else "open_not_found"
            elif verb not in QUIET:
                self.mark("first")
                (self.too_much if self.done.is_set() else self.acted).append(line)
                try:
                    now, table = self.elements, command.get("element", {}).get("table")
                    if table:
                        now = await self.lab.page.evaluate(ELEMENTS)
                    ok = await self.lab.apply(line, now, self.tables.get(table, []))
                    why = "" if ok else "stale_target"
                except Exception as e:  # noqa: BLE001 - a key that doesn't exist, for example
                    ok, why = False, f"failed: {e}"[:100]
                await asyncio.sleep(0.05)
            told = {"cmd_id": command["cmd_id"], "ok": ok}
            told |= {"at": time.monotonic() - self.t0} if ok else {"error": why}
            await self.event("computer.command.results", results=[told])

    return Real


def bench_header(base, at, seq) -> bytes:
    return sys.modules[base.__module__].HEADER.pack(1, at, seq)
