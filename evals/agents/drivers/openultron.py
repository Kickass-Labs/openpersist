"""OpenUltron's Pilot, driven by its own code: it reads a window, asks the model, and carries out the lines it writes.

It runs on Windows only, so what it takes from Windows is empty here, and its tools answer from a script.
"""

import ctypes
import json
import os
import sys
import types
from unittest.mock import MagicMock

if os.name != "nt":
    ctypes.windll = MagicMock()
    ctypes.windll.user32.GetAsyncKeyState.return_value = 0
sys.path.insert(0, f"{sys.argv[1]}/src")
for name in ("ultron_brain", "desktop_control"):  # its other brain and its hands
    module = types.ModuleType(f"ultron.server.{name}")
    sys.modules[module.__name__] = module
from ultron import server
from ultron.server import openpersist_chat, pilot_mode

server.ultron_brain = sys.modules["ultron.server.ultron_brain"]
server.desktop_control = sys.modules["ultron.server.desktop_control"]
server.ultron_brain._DRAFTS = {}

SCREEN = {"window": "Report", "controls": ["#4 Edit Name", "#5 Button Export"]}


def tool(conversation, name, arguments, said):
    print("TOOL", name, json.dumps(arguments), flush=True)
    return json.dumps(SCREEN) if name == "desktop_elements" else "Clicked Export"


for request in ("Press the export button", "Press it again"):
    print("---", request, flush=True)
    print("SAID", "".join(pilot_mode.run("a", request, tool)), flush=True)
[chats] = openpersist_chat._chats.values()
print(len(chats), "connection", flush=True)
assert len(chats) == 1
print("FINISHED")
