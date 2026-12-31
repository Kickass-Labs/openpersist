"""Hands, eyes and ears for Freefall on Linux, where its own client can't click or listen yet.

Freefall's brain is its own, unchanged: `freefall serve`, with its planner and push to talk. This speaks its protocol (protocol/README.md there) the
way its Mac app does: pictures of the screen and the sound of the microphone go to it, and what it says is clicked and
typed. The talk key is held while the file that TALK names is there. Runs with Freefall's own Python.

    python freefall_hands.py ws://127.0.0.1:8765/v1/session
"""

import asyncio
import io
import json
import os
import struct
import sys
import time
from pathlib import Path

import mss
import websockets
from freefall.act.events import HeldState, plan_events
from freefall.act.mapping import Mapping
from freefall.commands import Command, parse_line
from PIL import Image

SCREEN, SOUND = 1, 2  # kinds of media
FPS, STILL = 8, 1.0  # looks a second, and seconds after which an unchanged picture is sent again
RATE = 24_000
BUTTONS = {"left": "1", "middle": "2", "right": "3"}
KEYS = {"return": "Return", "tab": "Tab", "space": "space", "delete": "BackSpace", "escape": "Escape", "cmd": "super", "option": "alt", "control": "ctrl", "shift": "shift", "up": "Up", "down": "Down", "left": "Left", "right": "Right", "home": "Home", "end": "End", "pageup": "Prior", "pagedown": "Next", "forwarddelete": "Delete"}  # fmt: skip
SILENT = {"say", "done", "note", "task", "inspect", "answer"}  # nothing to do for the hands


class Hands:
    def __init__(self, socket):
        self.socket, self.began, self.session = socket, time.monotonic(), None
        self.held, self.seq, self.size = HeldState(), 0, None

    def now(self) -> float:
        return time.monotonic() - self.began

    async def send(self, kind: str, **data):
        line = {"type": kind, "data": data, "ts": self.now()} | (
            {"session": self.session} if self.session else {}
        )
        await self.socket.send(json.dumps(line))

    async def media(self, kind: int, seq: int, data: bytes):
        await self.socket.send(struct.pack(">BdI", kind, self.now(), seq) + data)

    async def look(self):
        with mss.mss() as eyes:
            before, sent = None, 0.0
            while True:
                began, captured = time.monotonic(), self.now()
                shot = eyes.grab(eyes.monitors[1])
                if shot.rgb != before or began - sent > STILL:
                    before, sent = shot.rgb, began
                    file = io.BytesIO()
                    Image.frombytes("RGB", shot.size, shot.rgb).save(file, "JPEG", quality=85)
                    self.seq += 1
                    self.size = shot.size
                    await self.media(SCREEN, self.seq, file.getvalue())
                    await self.send(
                        "media.frame.meta",
                        seq=self.seq,
                        width=shot.width,
                        height=shot.height,
                        display=1,
                        scale=1,
                        changed_rect=[],
                        captured=captured,
                    )
                await asyncio.sleep(max(0.01, began + 1 / FPS - time.monotonic()))

    async def post(self, event):
        if event.kind == "sleep":
            await asyncio.sleep(event.ms / 1000)
            return
        do = []
        if event.x is not None:
            do = ["mousemove", str(round(event.x)), str(round(event.y))]
        if event.kind in ("mouse_down", "mouse_up"):
            do += [event.kind.replace("_", ""), BUTTONS[event.button]]
        elif event.kind == "scroll":
            do += ["click", "--repeat", str(abs(event.dy) or 1), "4" if event.dy > 0 else "5"]
        elif event.kind in ("key_down", "key_up"):
            do += [event.kind.replace("_", ""), KEYS.get(event.key, event.key)]
        elif event.kind == "unicode":
            do += ["type", "--delay", "10", "--", event.text]
        await (await asyncio.create_subprocess_exec("xdotool", *do)).wait()

    async def act(self, wire: dict):
        line, answer = wire["line"], {"cmd_id": wire["cmd_id"], "ok": True}
        print(f"{time.time():.2f} {wire.get('mode')} {line}", flush=True)
        command = parse_line(line, width=self.size[0], height=self.size[1])
        if not isinstance(command, Command):
            answer |= {"ok": False, "error": f"bad_command: {getattr(command, 'reason', line)}"}
        elif command.verb not in SILENT:
            wide, tall = self.size
            for event in plan_events(command, Mapping(wide, tall, 0, 0, wide, tall, 1), self.held):
                await self.post(event)
        await self.send("computer.command.results", results=[answer | {"at": self.now()}])

    async def listen(self):
        microphone = await asyncio.create_subprocess_exec(
            "parec", f"--rate={RATE}", "--channels=1", "--format=s16le", "--latency-msec=20",
            stdout=asyncio.subprocess.PIPE,
        )  # fmt: skip
        seq, key, held = 0, Path(os.environ["TALK"]), False
        while sound := await microphone.stdout.read(RATE // 10 * 2):
            if len(sound) % 2:
                sound += await microphone.stdout.readexactly(1)
            before, held = held, key.exists()
            if held:
                seq += 1
                await self.media(SOUND, seq, sound)
            elif before:
                await self.send("input.audio.end")

    async def run(self):
        await self.send(
            "session.create", client="hands/1", mode="drive", modes=["dry-run", "drive"], input_backend="xdotool",
            platform="linux", capture="screen", drive_consent=True, capabilities=[],
            displays=[{"id": 1, "width_pt": 1280, "height_pt": 800, "scale": 1, "origin": [0, 0]}],
        )  # fmt: skip
        loop, tasks, requests = asyncio.get_running_loop(), set(), []

        def start(work):
            tasks.add(task := loop.create_task(work))
            task.add_done_callback(lambda t: (tasks.discard(t), t.cancelled() or t.result()))

        async for message in self.socket:
            if isinstance(message, bytes):
                continue
            event = json.loads(message)
            kind, data = event["type"], event["data"]
            if kind == "session.created":
                self.session = data["session"]
                await self.send(
                    "client.state",
                    held=[],
                    frontmost_app=None,
                    pointer={"x": 640, "y": 400},
                    drive_consent=True,
                )
                start(self.look())
                while self.seq < 2:
                    await asyncio.sleep(0.05)
                start(self.listen())
                print("ready", flush=True)
            elif kind == "computer.commands":
                for wire in data["cmds"]:
                    await self.act(wire)
            elif (
                kind == "task.updated" and data["state"] == "active"
            ):  # like Memory.swift: 12 requests, 200 letters
                print(f"{time.time():.2f}", kind, data, flush=True)
                asked = " ".join(data["title"].split())[:200]
                requests = [asked, *(r for r in requests if r.lower() != asked.lower())][:12]
                recent = "Recent tasks (newest first): " + " | ".join(requests)
                await self.send("memory.set", text=recent[:1500])
            elif kind == "confirm.request":  # before every click, because nothing on the page has a name
                await self.send("confirm.reply", confirm_id=data["confirm_id"], approved=True)
                print(f"{time.time():.2f} said yes to", data["summary"], flush=True)
            elif kind not in ("clock.report", "computer.safety.started", "computer.safety.finished"):
                print(f"{time.time():.2f}", kind, data, flush=True)


async def main():
    async for socket in websockets.connect(sys.argv[1], max_size=None):  # the brain may not be up yet
        try:
            await Hands(socket).run()
        except websockets.ConnectionClosed as e:
            print("closed", e, flush=True)


asyncio.run(main())
