# Quick start

Get a model to call your function over a live connection, and then let it see your screen and hear you. It is the same on Windows, a Mac and Linux.

## 1. Install uv

uv brings the right Python and openpersist by itself. If you don't have it, install it with one line.

On a Mac or Linux:

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows, in PowerShell:

```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then open a new window.

## 2. Get a server

Take one of these three. Your program is the same with each of them, so you can change your mind later.

### On your own computer

It is free, needs no key, and nothing leaves your computer. It takes a Windows or Linux computer with a graphics card, or a Mac with an Apple chip.

```
uv tool install https://github.com/Kickass-Labs/openpersist/archive/main.zip
openpersist up
```

The first start downloads the model itself, one that suits your computer. That is 4 to 8 GB, because an open model is that big, and it happens once. When it says this, it is ready:

```text
Ready at ws://127.0.0.1:8080 with the model gemma-4-12b. Ctrl+C stops it.
```

Leave that window open, and go on in a second one.

Already have models in Ollama or LM Studio? `openpersist models` shows which ones work.

### On your own computer, with the model somewhere else

Your computer needs no graphics card for this. Give the address of the server that has the model, such as vLLM on a rented GPU:

```
uv tool install https://github.com/Kickass-Labs/openpersist/archive/main.zip
openpersist up --at https://gpu.example.com
```

If that server wants a key, set it as `ENGINE_KEY` first. openpersist finds out what kind of server it is and what the model can do, and tries it before it says `Ready`. [More about it](models.md#a-model-server-that-already-runs).

### On a server that already runs

Nothing is installed or downloaded. You need the server's address and a key. Set both in the window you work in.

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
# dependencies = ["openpersist @ https://github.com/Kickass-Labs/openpersist/archive/main.zip"]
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

Run it:

```
uv run first.py
```

You see the model's answer, and then `{'kitchen': True}`. The model asked for `switch_light`, and your own code carried it out. That is the whole idea: the model only ever asks, and your code decides.

**Always set `instructions`.** They tell the model what its job is and how to answer. Without them, it may just repeat what someone says to it.

If the server has several models, you get its first one. To pick another, name it: `openpersist.connect("gemma-4-12b", ...)`.

## 4. Let it see and hear

This one watches your screen and listens to you, until you stop it. Save it as `agent.py`:

```python
# /// script
# requires-python = ">=3.11"
# dependencies = ["openpersist @ https://github.com/Kickass-Labs/openpersist/archive/main.zip"]
# ///
import asyncio

import openpersist


async def remember(note: str) -> str:
    """Writes down something that the user wants to remember."""
    with open("notes.txt", "a", encoding="utf-8") as file:
        file.write(note + "\n")
    return "written down"


async def main() -> None:
    async with openpersist.connect(
        instructions="You see the user's screen and hear the user. Answer in one short sentence.",
        tools=[remember],
    ) as live:
        live.watch(openpersist.screen)
        live.listen()
        print("Talk to it. Ctrl+C stops it.")
        async for event in live:
            if event["type"] == "response.output_text.done":
                print(event["text"])


try:
    asyncio.run(main())
except KeyboardInterrupt:
    pass
```

Run it with `uv run agent.py`, and ask "What is on my screen?" or say "Remember what this page is about." Then put your own functions in place of `remember`, and you have your own agent.

- **On a Mac,** the system asks once whether your terminal may see the screen and hear you. After you allow the screen, quit the terminal and open it again.
- **On Linux,** the microphone needs one package: `sudo apt install libportaudio2`.
- **Your screen and your voice go to the server.** On your own computer, that is nobody else.

## Next

- **You have an agent, such as Freefall or Opensky?** One command connects it: [open source agents](agents.md).
- **Your app already uses OpenAI's Realtime API?** Change the address, the key and the model's name: [with OpenAI's package](protocol.md#with-openais-package).
- **You build your own?** [Python](python.md) has the rest, and [web pages](web.md) have a client of their own.
- **Something went wrong?** [Fix a problem](problems.md).
