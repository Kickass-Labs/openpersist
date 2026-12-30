# Quick start

Get a model to call your function over a live connection, and then let it see your screen and hear you.

You need a Windows or Linux computer with a graphics card, or a Mac with an Apple chip. Without one, [use a model that runs elsewhere](#with-a-model-that-runs-elsewhere).

## 1. Install uv

uv brings Python and openpersist.

On a Mac or Linux:

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows, in PowerShell:

```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then open a new window.

## 2. Start it

### On your own computer

It is free, needs no account, and nothing leaves your computer.

```
uv tool install openpersist
openpersist up
```

The first start downloads the model itself, one that suits your computer, and a small one that writes down speech. Together that is 5 to 9 GB, once. If it breaks off, start it again, and it goes on where it was. When it says this, it is ready:

```text
Ready at ws://127.0.0.1:8080 with the model gemma-4-12b. Ctrl+C stops it.
```

Leave that window open, and go on in a second one.

Already have models in Ollama or LM Studio? `openpersist models` shows which ones work.

### With a model that runs elsewhere

Does your model already run in vLLM or another model server? Give its address. Your computer then needs no graphics card:

```
uv tool install openpersist
openpersist up --at https://gpu.example.com
```

If that server wants a key, set it as `ENGINE_KEY` first. [More about it](models.md#a-model-server-that-already-runs).

### On another computer

- **You have a GPU at home or rented:** install and start openpersist there, and [reach it over SSH](server.md#your-gpu-is-on-another-computer).
- **openpersist already runs on a server of yours:** set [its address and key](server.md#put-it-on-the-internet), and install nothing.

## 3. Run your first session

Save this as `first.py`:

```python
# /// script
# requires-python = ">=3.11"
# dependencies = ["openpersist"]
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

You see the model's answer, and then `{'kitchen': True}`. The model asked for `switch_light`, and your own code carried it out.

**Always set `instructions`.** They tell the model what its job is and how to answer. Without them, it may just repeat what someone says to it.

If the server has several models, you get its first one. To pick another, name it: `openpersist.connect("gemma-4-12b", ...)`.

## 4. Let it see and hear

This one watches your screen and listens to you, until you stop it. Save it as `agent.py`:

```python
# /// script
# requires-python = ">=3.11"
# dependencies = ["openpersist"]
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

Run it with `uv run agent.py`, and ask "What is on my screen?" or say "Remember what this page is about."

- **On a Mac,** the system asks once whether your terminal may see the screen and hear you. After you allow the screen, quit the terminal and open it again.
- **On Linux,** the microphone needs one package: `sudo apt install libportaudio2`.
- **Your screen and your voice go to the server.** On your own computer, that is nobody else.

## Next

- **You have an agent, such as Freefall, TerpPilot or Opensky?** One command connects it: [open source agents](agents.md).
- **Your app already uses OpenAI's Realtime API?** Change the address, the key and the model's name: [with OpenAI's package](protocol.md#with-openais-package).
- **You build your own?** [Python](python.md) has the rest, and [web pages](web.md) have a client of their own.
- **Your coding agent does the work?** `openpersist skill` [teaches it](coding-agents.md).
- **Something went wrong?** [Fix a problem](problems.md).
