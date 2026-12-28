"""Pombagira's planner: its own requests, read line by line on a thread, as when it carries out what someone says."""

import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, f"{sys.argv[1]}/src")
from PIL import Image
from pombagira import openpersist
from pombagira.brain import Brain

address = os.environ["OPENPERSIST_SERVER"].replace("ws", "http", 1) + "/v1"
settings = {
    "api": "chat",
    "base_url": address,
    "model": "test",
    "key_env": None,
    "tier": None,
    "effort": None,
}
brain, never = Brain(settings), threading.Event()
picture = Image.open(Path(os.environ["FILES"]) / "frame.jpg")
turns = [("user", "REQUEST: Press the export button", None)]
for result in (("RESULT: here is the screen", picture), None):
    lines = []
    for line in brain.lines(turns, never):
        print("LINE", line, flush=True)
        lines.append(line)
    if result:
        turns += [("assistant", "\n".join(lines), None), ("user", *result)]
assert lines == ["click Export", "done Exported."], lines
print("--- a long plan, stopped", flush=True)
stop = threading.Event()
for _ in brain.lines([*turns, ("assistant", "\n".join(lines), None), ("user", "REQUEST: Go on", None)], stop):
    stop.set()
print("ONCE", brain.once("Answer yes or no.", "Shall I?", never), flush=True)
assert brain.usage.input and brain.usage.output, "it counts what it takes"
sessions = [session for some in openpersist._sessions.values() for session in some]
assert len(sessions) == 2, "one for its plans, and one for other questions"
print("FINISHED")
