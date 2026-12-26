"""TerpPilot's brain for openpersist, made and asked by TerpPilot's own code, which also reads its steps.

It runs on Windows only, so what it takes from Windows is empty here: no window is read and no button pressed.
"""

import asyncio
import base64
import ctypes
import importlib.abc
import importlib.machinery
import os
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

FILES = Path(os.environ["FILES"])
WINDOWS = ("comtypes", "pythoncom", "pywintypes", "winreg", "winrt", "winsound", "win32", "pycaw", "msvcrt")


class Empty(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.startswith(WINDOWS):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        module = MagicMock(__path__=[], __spec__=spec)
        module.__name__ = spec.name
        return module

    def exec_module(self, module):
        pass


if os.name != "nt":
    sys.meta_path.insert(0, Empty())
    for name in ("WinDLL", "OleDLL", "windll", "oledll", "WinError", "get_last_error", "HRESULT"):
        setattr(ctypes, name, MagicMock())
    ctypes.WINFUNCTYPE = ctypes.CFUNCTYPE
    sys.modules["_ctypes"].COMError = type("COMError", (Exception,), {})
sys.path.insert(0, f"{sys.argv[1]}/src")
import brain
import pilot
from steps import Steps

WINDOW = '\n\nThe window "Report":\n[4] Edit "Name" = "Q4"\n[5] Button "Export"\n'


def ask(planner, text, picture=None):
    steps = Steps()
    got = planner.ask(
        text, lambda piece: [print("ACT", step, flush=True) for step in steps.add(piece)], picture
    )
    print("ANSWER", got["text"], f"{got['total']} ms", flush=True)
    return got["text"]


picture = base64.b64encode((FILES / "frame.jpg").read_bytes()).decode()
planner = brain.make("brain", pilot.SYSTEM + pilot.DESK)
print(type(planner).__name__, len(planner.rules), "letters of rules", flush=True)
print("--- a request, with a picture", flush=True)
ask(planner, "Press the export button" + WINDOW, picture)
print("--- a window with a lot in it", flush=True)
rows = "".join(f'[{n}] ListItem "Row {n} of a long list of things"\n' for n in range(10, 600))
ask(planner, "Press it again" + WINDOW + rows)
print("--- the connection breaks", flush=True)
session = planner.session
asyncio.run_coroutine_threadsafe(planner.socket.close(), planner.loop).result()
ask(planner, "And once more" + WINDOW)
assert planner.session == session
print("--- the user stops it", flush=True)
got = planner.ask("Read me the whole report" + WINDOW, lambda piece: planner.drop())
print("ANSWER", got["text"][:40], flush=True)
assert planner.dropped and len(got["text"]) < 1000
print("--- the thinker", flush=True)
thinker = brain.make("thinker", "Answer in one sentence.")
ask(thinker, "What is a good name for this report?")
for one in planner, thinker:
    one.close()
time.sleep(1.5)
print("FINISHED")
