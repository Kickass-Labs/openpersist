# Quick start

Get a model to call your function over a live connection. It takes three steps: get a server, point at it, run a small program.

You need Python 3.11 or newer. Your app can run on Windows, a Mac or Linux.

## 1. Get a server

Take one of these two.

### On your own computer

It is free, needs no key, and nothing leaves your computer. It takes a Windows or Linux computer with a graphics card, or a Mac with an Apple chip.

On a Mac or Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install "openpersist[server] @ git+https://github.com/Kickass-Labs/openpersist"
openpersist up
```

On Windows, in PowerShell:

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install "openpersist[server] @ git+https://github.com/Kickass-Labs/openpersist"
openpersist up
```

The first start downloads a model that suits your computer, 4 to 8 GB. Then it says where it is and which model it runs:

```text
Ready at ws://127.0.0.1:8080 with the model gemma-4-12b. Ctrl+C stops it.
```

Leave that window open, and go on in a second one. Activate `.venv` there too.

### On a server that already runs

You need its address and a key. Put both in the environment, and never in your code.

On a Mac or Linux:

```
export OPENPERSIST_SERVER=wss://live.example.com
export OPENPERSIST_KEY=your-key
```

On Windows, in PowerShell:

```
$env:OPENPERSIST_SERVER = "wss://live.example.com"
$env:OPENPERSIST_KEY = "your-key"
```

Both last until you close the window.

## 2. Connect

Does your app already use OpenAI's Realtime API? Then change three values. If not, take our client.

### Your app already uses OpenAI's Realtime API

Change the address, the key and the model's name. The rest of your code stays.

```python
import os

import openai

client = openai.AsyncOpenAI(
    base_url=os.environ.get("OPENPERSIST_SERVER", "ws://127.0.0.1:8080").replace("ws", "http", 1) + "/v1",
    api_key=os.environ.get("OPENPERSIST_KEY", "none"),
)
async with client.realtime.connect(model="gemma-4-12b") as live:
    ...
```

Answers are text and calls to your functions. There is no speech out. [Where we differ from OpenAI](protocol.md#where-we-differ-from-openai) lists the rest.

### Your app has no live connection yet

Install the client. It is small, and needs no GPU. If you installed the server above, you already have it.

```
pip install git+https://github.com/Kickass-Labs/openpersist
```

Save this as `first.py`. If your server runs another model, put its name in.

```python
import asyncio

import openpersist

lights = {"kitchen": False}


async def switch_light(room: str, on: bool) -> str:
    """Turns the light in a room on or off."""
    if room not in lights:
        return f"There is no {room}. The rooms are: {', '.join(lights)}."
    lights[room] = on
    return "done"


async def main() -> None:
    async with openpersist.connect(
        "gemma-4-12b", instructions="You look after a house.", tools=[switch_light]
    ) as live:
        print(await live.ask("Please turn on the light in the kitchen."))
        print(lights)


asyncio.run(main())
```

## 3. Run it

```
python first.py
```

You see the model's answer, and then `{'kitchen': True}`. The model asked for `switch_light`, and your own code carried it out. That is the whole idea: the model only ever asks, and your code decides.

## Next

- Show it a screen or a camera, and let it hear you: [Python](python.md) or [web pages](web.md).
- Connect an agent that you already use: [open source agents](agents.md).
- Take another model: [models](models.md).
- Something went wrong? [Fix a problem](problems.md).
