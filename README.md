# openpersist

Live sessions for open models. Video, audio and text stream in over one open connection. Text and calls to your own functions stream out. You pick the model by name, and your app stays the same when you pick another.

[![PyPI](https://img.shields.io/pypi/v/openpersist)](https://pypi.org/project/openpersist/)
[![Tests](https://github.com/Kickass-Labs/openpersist/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/Kickass-Labs/openpersist/actions/workflows/test.yml)
[![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](https://www.apache.org/licenses/LICENSE-2.0)

[Quick start](docs/start.md) · [Documentation](docs/README.md) · [Examples](examples) · [Manifesto](MANIFESTO.md) · [Contributing](CONTRIBUTING.md)

![Your app sends video, sound and text over one open connection. The model's words and function calls come back the same way.](docs/how-it-works.svg)

- **Sessions survive.** If a server or the connection breaks, the session goes on where it was. No call is lost, and none is carried out twice.
- **OpenAI's Realtime format.** Its official clients work with only the address changed.
- **Yours to run.** One command on your own computer, or the model on a rented GPU and the rest wherever you like.
- **Fast.** On an RTX 4080 with `gemma-4-12b`, a function call begins [about 0.2 seconds](docs/how-it-works.md#how-fast-it-is) after a new picture and a request.

It is early. The connection may still change, and there is no speech out yet.

## Start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), and a graphics card or a Mac with an Apple chip. It works on Windows, a Mac and Linux:

```
uv tool install openpersist
openpersist up
```

The first start downloads a model that suits your computer, once: 4 to 8 GB. After that, everything stays on your computer.

| Your computer | Model |
| --- | --- |
| NVIDIA card with 16 GB, or a Mac with 24 GB | `gemma-4-12b` |
| NVIDIA card with 8 GB, or a Mac with 16 GB | `gemma-4-e4b` |
| Anything smaller, or a card from AMD or Intel | `gemma-4-e2b` |

All three see, hear and call your functions. [More models](docs/models.md) work too, also those you have in Ollama, LM Studio, vLLM or llama.cpp. If the model runs somewhere else, use `openpersist up --at https://gpu.example.com`.

Then, in a second window:

- **Connect an agent that you like.** `openpersist connect opensky` does it, and [eleven more](docs/agents.md) work the same way. So do [Pipecat, LiveKit, Strands and OpenAI's Agents SDK](docs/frameworks.md), with a changed address.
- **Or build your own.** The [quick start](docs/start.md) has a first program to copy.
- **Or let your coding agent build it.** `openpersist skill`, in your project's folder, teaches [Claude Code, Codex, Gemini, Grok Build and Hermes](docs/coding-agents.md) how.
- **Or keep the app you have.** If it uses OpenAI's Realtime API, [change the address, the key and the model's name](docs/protocol.md#with-openais-package).

## Build with it

Declare what the model can do as ordinary functions. The docstring and type hints tell the model how to use them.

```python
import openpersist


async def open_door(room: str) -> str:
    """Opens the door of a room."""
    ...
    return "it is open"


async with openpersist.connect(
    "gemma-4-12b", instructions="You run the front desk.", tools=[open_door]
) as live:
    live.watch(openpersist.screen)  # or your own function that returns a JPEG or PNG
    live.listen()  # the microphone; a pause in speech starts an answer
    print(await live.ask("What do you see?"))  # or in writing, and wait for the words

    async for event in live:  # everything, as it happens
        ...
```

| | |
| --- | --- |
| `watch(function)`, `see(picture)` | Show it frames, all the time or one by one |
| `listen()`, `hear(pcm)` | Let it hear the microphone, or sound that you have |
| `say(text)`, `ask(text)` | Tell it something in writing; `ask` waits for the answer |
| `answer()`, `stop()` | Ask for an answer now, or stop the one being written |
| `change(instructions)` | Give it a new job partway through |
| `live.id` | Keep this, and `connect(..., session=id)` picks the session up in another program |

[Python](docs/python.md) has the rest. Web pages have [a client of their own](docs/web.md), and other languages use [the connection](docs/protocol.md) itself, a WebSocket with JSON events.

## Examples

| | |
| --- | --- |
| [`talk.py`](examples/talk.py) | Works in a browser window while you talk to it |
| [`home.py`](examples/home.py) | Watches a camera in Home Assistant, and tells it when someone comes |
| [`thermostat.py`](examples/thermostat.py) | The smallest app: the model sets a temperature in your program |
| [`web.html`](examples/web.html) | A web page with camera, microphone and text. `web.py` beside it serves it |

## Help and contributing

- **Something doesn't work?** See [how to fix a problem](docs/problems.md), or [open an issue](https://github.com/Kickass-Labs/openpersist/issues/new/choose).
- **A question, or something you made?** Bring it to [Discussions](https://github.com/Kickass-Labs/openpersist/discussions).
- **Want to change something?** [CONTRIBUTING.md](CONTRIBUTING.md) says how. The tests need no graphics card.
- **Found a security problem?** [Report it privately](SECURITY.md).

## Licence

Apache 2.0, see [LICENSE](LICENSE). The adapter in `evals/freefall` changes files of Freefall, which has [its own](evals/freefall/LICENSE).
