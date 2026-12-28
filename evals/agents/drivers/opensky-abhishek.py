"""Abhishek764's opensky: its own agent and its own tools, set up with its own command. Only the mouse and the screen
are ours."""

import sys
import threading

sys.path.insert(0, f"{sys.argv[1]}/src")
import os
from pathlib import Path

from opensky import cli
from opensky.agent import Agent
from opensky.config import load_config
from opensky.llm import make_client
from opensky.screen import Screenshot
from opensky.tools import ToolBox
from PIL import Image

os.environ["OPENSKY_HOME"] = f"{os.environ['SETTINGS']}/opensky"
os.environ["OPENSKY_API_KEY"] = "key"
address = os.environ["OPENPERSIST_SERVER"].replace("ws", "http", 1) + "/v1"
cli.main(["init", "--provider", "openpersist", "--base-url", address, "--model", "test"])
picture = Image.open(Path(os.environ["FILES"]) / "frame.jpg")


class Hands:
    def click(self, x, y, **_):
        print("CLICK", x, y, flush=True)


config = load_config()
client = make_client(config)
tools = ToolBox(Hands(), lambda: Screenshot(picture.copy(), 1.0, 0, 0))
agent = Agent(
    client, config.resolve()[1], tools, settle_seconds=0.1, on_event=lambda *e: print(*e, flush=True)
)
for request in ("Press the export button", "Press it twice", "Press it again"):  # its older pictures go
    print("SAID", agent.run(request), flush=True)
socket = client.session.socket
print("--- a story, stopped", flush=True)
writing, story = threading.Event(), client.create
client.create = lambda **asked: heard(story(**asked))


def heard(chunks):
    for chunk in chunks:
        yield chunk
        agent.stop()


agent.on_event = lambda *e: print(*e, flush=True)
print("SAID", agent.run("Tell me a story"), flush=True)
client.create = story
print("SAID", agent.run("What did I ask?"), flush=True)
assert client.session.socket is socket, "one connection is enough"
print("FINISHED")
