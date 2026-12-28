"""sahilmahendrakar's OpenDive: its hand-off to an online model, set up with its own settings. The Mac is ours."""

import io
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, sys.argv[1])
os.environ |= {"OPENAI_API_KEY": "key", "XDG_CONFIG_HOME": os.environ["SETTINGS"]}
from fastcu import settings
from fastcu.agent import client, openpersist
from fastcu.agent.loop import Agent
from fastcu.live.macos import Shot
from PIL import Image

png = io.BytesIO()
Image.open(Path(os.environ["FILES"]) / "frame.jpg").save(png, "PNG")
values = settings.load().values
model = client.make_client(values)
print("MODELS", model.models(), flush=True)
mac = MagicMock()
mac.screenshot.return_value = Shot(png.getvalue(), 1280, 800, 1280, 800)
mac.front.return_value = {"name": "Editor"}


def log(*said, **more):
    print("LOG", *said, more, flush=True)


for request in ("Press the export button", "Is it exported?"):
    agent = Agent(
        model,
        client.model_id(values),
        ops=mac,
        ask=lambda *_: True,
        log=log,
        dry_run=False,
        sleep=lambda _: None,
    )
    done = agent.run(request)
    print("DONE", done, flush=True)
    assert done.status == "done" and done.input_tokens and done.output_tokens
print(mac.mock_calls, flush=True)
assert mac.mouse_click.called, "it did not click"
assert sum(map(len, openpersist._sessions.values())) == 1, "one connection is enough"
print("FINISHED")
