# Quick start

Get a model to call your function over a live connection, in three steps. It is the same on Windows, a Mac and Linux.

## 1. Install

You need [Git](https://git-scm.com/downloads) and uv, which brings the right Python by itself. If you don't have uv, install it with one line.

On a Mac or Linux:

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows, in PowerShell:

```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Open a new window, and install openpersist:

```
uv tool install git+https://github.com/Kickass-Labs/openpersist
```

It is small, about 17 MB. No model comes with it.

## 2. Get a server

Take one of these two.

### On your own computer

It is free, needs no key, and nothing leaves your computer. It takes a Windows or Linux computer with a graphics card, or a Mac with an Apple chip.

```
openpersist up
```

The first start downloads the model itself, one that suits your computer. That is 4 to 8 GB, because an open model is that big, and it happens once. When it says this, it is ready:

```text
Ready at ws://127.0.0.1:8080 with the model gemma-4-12b. Ctrl+C stops it.
```

Leave that window open, and go on in a second one.

### On a server that already runs

The model runs there, so nothing big is downloaded. You need the server's address and a key. Set both in the window you work in.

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

They last until you close the window. Never put the key in your code.

## 3. Run your first session

Save this as `first.py`:

```python
# /// script
# requires-python = ">=3.11"
# dependencies = ["openpersist @ git+https://github.com/Kickass-Labs/openpersist"]
# ///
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
        instructions="You look after a house. Always say what you did.", tools=[switch_light]
    ) as live:
        print(await live.ask("Please turn on the light in the kitchen."))
        print(lights)


asyncio.run(main())
```

Does your server have several models? Then put the name of one first, as in `openpersist.connect("gemma-4-12b", ...)`. A model from `openpersist up` needs no name.

Run it:

```
uv run first.py
```

You see the model's answer, and then `{'kitchen': True}`. The model asked for `switch_light`, and your own code carried it out. That is the whole idea: the model only ever asks, and your code decides.

**Always set `instructions`.** They tell the model what its job is and how to answer. Without them, it may just repeat what someone says to it.

## Next

- **You have an agent, such as Freefall or Opensky?** One command connects it: [open source agents](agents.md).
- **Your app already uses OpenAI's Realtime API?** Change the address, the key and the model's name: [with OpenAI's package](protocol.md#with-openais-package).
- **You build your own?** Show it a screen or a camera, and let it hear you: [Python](python.md) or [web pages](web.md).
- **Something went wrong?** [Fix a problem](problems.md).
