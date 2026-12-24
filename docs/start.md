# Quick start

Get a model to call your function over a live connection. It takes three steps: get a server, point at it, run a small program.

You need Python 3.11 or newer and [Git](https://git-scm.com/downloads). Your app can run on Windows, a Mac or Linux.

Check it with `python3 --version`, or `python --version` on Windows. The one that comes with Apple's developer tools is 3.9, which is too old and makes the installation hang: get a newer one from [python.org](https://www.python.org/downloads/) or with `brew install python`, and open a new window.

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

If PowerShell says that running scripts is disabled, run `Set-ExecutionPolicy -Scope Process RemoteSigned` in that window and try again. The second window will need it too.

The first start downloads a model that suits your computer, 4 to 8 GB. Then it says where it is and which model it runs:

```text
Ready at ws://127.0.0.1:8080 with the model gemma-4-12b. Ctrl+C stops it.
```

Leave that window open, and go on in a second one. Go to the same folder there and run the line with `activate` again.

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

Change the address, the key and the model's name. The rest of your code stays. This is a whole program, which needs `pip install "openai[realtime]"`. Save it as `first.py`:

```python
import asyncio
import json
import os

import openai

MODEL = "gemma-4-12b"  # the name that your server printed
SWITCH_LIGHT = {
    "type": "function",
    "name": "switch_light",
    "description": "Turns the light in a room on or off.",
    "parameters": {
        "type": "object",
        "properties": {"room": {"type": "string"}, "on": {"type": "boolean"}},
        "required": ["room", "on"],
    },
}
lights = {"kitchen": False}
client = openai.AsyncOpenAI(
    base_url=os.environ.get("OPENPERSIST_SERVER", "ws://127.0.0.1:8080").replace("ws", "http", 1) + "/v1",
    api_key=os.environ.get("OPENPERSIST_KEY", "none"),
)


async def main() -> None:
    async with client.realtime.connect(model=MODEL) as live:
        job = "You look after a house. Always say what you did."
        await live.session.update(session={"type": "realtime", "instructions": job, "tools": [SWITCH_LIGHT]})
        text = {"type": "input_text", "text": "Please turn on the light in the kitchen."}
        await live.conversation.item.create(item={"type": "message", "role": "user", "content": [text]})
        await live.response.create()  # nothing is answered before you ask for it
        called = False
        async for event in live:
            if event.type == "response.function_call_arguments.done":
                wanted = json.loads(event.arguments)
                lights[wanted["room"]] = wanted["on"]
                result = {"type": "function_call_output", "call_id": event.call_id, "output": "done"}
                await live.conversation.item.create(item=result)
                called = True
            elif event.type == "response.output_text.done":
                print(event.text)
            elif event.type == "response.done":
                if not called:
                    break
                called = False
                await live.response.create()  # and again once every call has its result
    print(lights)


asyncio.run(main())
```

Answers are text and calls to your functions. There is no speech out. [Where we differ from OpenAI](protocol.md#where-we-differ-from-openai) lists the rest.

### Your app has no live connection yet

Install the client. It is small, and needs no GPU. If you installed the server above, you already have it.

```
pip install git+https://github.com/Kickass-Labs/openpersist
```

Save this as `first.py`:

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
        instructions="You look after a house. Always say what you did.", tools=[switch_light]
    ) as live:
        print(await live.ask("Please turn on the light in the kitchen."))
        print(lights)


asyncio.run(main())
```

If your server has several models, name one first: `openpersist.connect("gemma-4-12b", ...)`.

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
