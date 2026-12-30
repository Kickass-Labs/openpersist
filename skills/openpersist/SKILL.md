---
name: openpersist
description: Build real-time agents that see, hear and act, with openpersist. Use when a project should stream video, a screen, a camera, a microphone or text to an open model (Gemma, Qwen) and get text, speech and function calls back, when an app or agent on OpenAI's Realtime API should run on an open model instead, or when code imports openpersist or runs the openpersist command.
license: Apache-2.0
---

# openpersist

openpersist keeps a live session open between an app and an open model. Video, sound and text go in. Text, speech and calls to the app's own functions come out. The app carries the functions out. The connection is OpenAI's Realtime format.

## Install

```bash
uv add openpersist             # into a project
uv tool install openpersist    # the command, for the server
```

With pip: `pip install openpersist`. It needs Python 3.11 or newer.

## Read the documentation

It comes with the package and fits the installed version. Read the page before you write code for its subject:

```bash
openpersist docs            # the pages, and the folder they are in
openpersist docs python     # one page
```

| Page | For |
| --- | --- |
| `start` | A first program, and one that sees the screen and hears |
| `python` | Everything in the Python client |
| `web` | A web page: camera, microphone, shared screen, short-lived keys |
| `protocol` | Every event, OpenAI's package, any other language |
| `agents` | Connecting Freefall, Opensky and other open source agents |
| `frameworks` | Pipecat, LiveKit, Strands, OpenAI's Agents SDK and LangChain |
| `models` | Which model, and using Ollama, LM Studio or vLLM |
| `server` | Running a server, and putting one on the internet |
| `problems` | What an error means |

If the command is missing, run `uv run openpersist docs`, or read `https://raw.githubusercontent.com/Kickass-Labs/openpersist/main/docs/PAGE.md`.

## Pick the way in

| The project | Do this |
| --- | --- |
| Is in Python | Use the client below |
| Is a web page, or runs in Node | Copy `openpersist.js` next to it, and read `web`. `openpersist docs` says where the file is |
| Already uses OpenAI's Realtime API | Keep its code. Change the address, the key and the model's name: `protocol` |
| Uses Pipecat, LiveKit or another agent framework | Give the framework the address of the server: `frameworks` |
| Is an open source agent, such as Freefall or Opensky | Run `openpersist connect NAME` in its folder: `agents` |
| Runs on slow or poor connections | WebRTC, one setting in both clients: `web` and `server`, under "WebRTC" |
| Is in another language | A WebSocket with JSON: `protocol`, under "A whole session" |

## Python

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


asyncio.run(main())
```

Inside the session:

- `live.watch(openpersist.screen)` shows it the screen. `openpersist.camera()` is a camera, with `openpersist[camera]` installed. For a window, give it a function that returns a JPEG or PNG as `bytes`.
- To let it speak up by itself, ask it to watch for something: `python`, under "Let it speak up by itself".
- `live.listen()` lets it hear the microphone. `await live.hear(pcm)` sends other sound.
- `async for event in live` gives every event, and keeps the session open.
- `live.read()` lets it read what is typed into the terminal.
- `connect(session=Path("app.session"))` goes on in the same session each time the program starts.

## Rules

- **Always set `instructions`:** the model's job, and how to answer. Without them it may only repeat what it hears.
- **Every function needs a docstring and a type for each argument.** The model sees nothing else of it. Return a short text that says what happened, because that is all the model learns.
- **Put checks in the function.** The model only asks. Before anything that can't be undone, ask the person there. The function may wait for the answer.
- **Give the person a way to ask** for whatever the model must not start by itself: `live.listen()`, or `live.read()` for what they type. Don't use `input()`: it holds up Ctrl+C.
- **An agent that watches on its own** goes on with `await live.answer()` after it has said something. Never send it another message for that: it replies to each one, without end. Tell it to act "each time" something happens and to stay silent in between, and try that with your model: some then stay silent all the time.
- **Mark a function that takes more than a few seconds** with `@openpersist.background`, or `background: true` in JavaScript. Otherwise the model sees nothing and can't act on what someone says until it ends. Give the model a second function to stop it.
- **To act once for each event,** such as ringing a phone when someone comes, mark the function with `@openpersist.once`, or `once: true` in JavaScript. The model then goes on watching by itself. Read `python`, under "Once for each time".
- **Don't write what the client does already:** connecting again, sending results back, taking a fresh picture after a call, keeping the newest frame of a camera, telling the model that a background function has ended.
- **For speech out, ask for it:** `connect(voice="F1")` and `live.speak()`, or `output_modalities: ["audio"]` in the protocol. In Python the person needs headphones. Tell the model in `instructions` to write plain sentences.
- **For a conversation that can be talked over,** or questions while functions run, add `duplex=True`. Read `python`, under "Talk over it".
- **Leave out the model's name** to get the server's first one. If the app listens, that one has to hear: look for `audio` under `input_modalities` in `GET /v1/models`, and otherwise name one that does.
- **One program for each session.** A second one that opens the same session cuts the first one off. Give a web page a session of its own.
- **Keep keys out of code, commits and web pages.** The client reads `OPENPERSIST_KEY`. A web page gets a short-lived key from its backend: `openpersist.short_key()`.

## The server

The client connects to `OPENPERSIST_SERVER`, or else to `ws://127.0.0.1:8080`. See what is there first:

```bash
curl -s http://127.0.0.1:8080/v1/models     # a server that already runs here
openpersist models                          # models that this computer has or can run
```

A sandbox without network access can hide a server that runs. If there is none, ask the developer which one they want:

- **This computer:** `openpersist up`. It needs a graphics card or a Mac with an Apple chip, and its first start downloads a model of 4 to 8 GB, so ask before you run it.
- **A model that runs elsewhere:** `openpersist up --at https://gpu.example.com`, with its key in `ENGINE_KEY`.
- **openpersist runs on another computer, and an agent there stops when the line breaks:** `openpersist up --at wss://live.example.com` beside the agent, with `OPENPERSIST_KEY`. The agent connects to `ws://127.0.0.1:8080`, and that connection stays.
- **An openpersist server elsewhere:** set `OPENPERSIST_SERVER` and `OPENPERSIST_KEY`.

`openpersist up` doesn't return. Run it in the background, and wait for the line that begins with `Ready at`.

## Check your work

Run the program against a server, and see one of its functions being called. `SessionError` and `DeviceError` say what is wrong in their last line; `openpersist docs problems` says what to do. If you had no server to try it on, tell the developer that it is untested.
