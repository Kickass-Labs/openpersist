"""Airflow's own OpenAI Realtime client over its own WebSocket, the one that it has for Windows. A Mac's needs a Mac.

That one insists on wss, so the stand has a certificate of its own.
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from runtime.host.windows.socket import open_socket
from runtime.realtime.enums import EventKind
from runtime.realtime.openai import OpenAIRealtime
from runtime.realtime.schema import SessionSetup, ToolSpec

FILES = Path(os.environ["FILES"])
os.environ["SSL_CERT_FILE"] = str(FILES / "certificate.pem")
ACT = ToolSpec(
    "act",
    "Run action lines on the Mac.",
    {"type": "object", "properties": {"lines": {"type": "array", "items": {"type": "string"}}}},
)
live = OpenAIRealtime(open_socket=open_socket, api_key="key", model="")
live.open(SessionSetup("You use a Mac.", [ACT]))


def turn():
    """Until it has said something, as its runner does it: every call is answered, then the model goes on."""
    said, end = "", time.monotonic() + 15
    while time.monotonic() < end:
        for event in live.poll(0.05):
            print(event.kind, event.text or event.tool, dict(event.arguments) or "", flush=True)
            if event.kind in (EventKind.FAILED, EventKind.CLOSED):
                sys.exit(1)
            if event.kind == EventKind.TOOL_CALL:
                live.answer_tool(event.call_id, "done")
            if event.kind == EventKind.SAID:
                said += event.text
            if event.kind == EventKind.TURN_DONE and said:
                return
    sys.exit("nothing said")


print("--- typed", flush=True)
live.send_picture((FILES / "frame.jpg").read_bytes())
live.send_text("Press the export button")
turn()
print("--- spoken", flush=True)
live.send_picture((FILES / "frame.jpg").read_bytes())
speech = (FILES / "speech24.pcm").read_bytes()
for i in range(0, len(speech), 4800):
    live.send_audio(speech[i : i + 4800])
    time.sleep(0.04)
turn()
live.close()
print("FINISHED")
