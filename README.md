# openpersist

Live sessions for open models. Video, audio and text stream in over one open connection. Text and calls to your own functions stream out. You pick the model by name, and your app stays the same when you pick another.

- **Sessions survive.** If a server or the connection breaks, the session goes on where it was. No call is lost, and none is carried out twice.
- **OpenAI's Realtime format.** Its official clients work with only the address changed.
- **Yours to run.** One command on your own GPU, or the model on a rented one and the rest wherever you like.

It is early. The connection may still change, and there is no speech out yet.

[Why we build it](MANIFESTO.md)

## Start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which brings the right Python by itself. The same two lines work on Windows, a Mac and Linux:

```
uv tool install openpersist
openpersist up
```

The first line installs openpersist, which is small: about 40 MB. The second runs a model on your own computer. It takes a graphics card, or a Mac with an Apple chip. Its first start downloads the model itself, once: 4 to 8 GB, because an open model is that big. [llama.cpp](https://github.com/ggml-org/llama.cpp), which runs it, comes along.

Is the model somewhere else, such as vLLM on a rented GPU? `openpersist up --at https://gpu.example.com` uses it from there. And if a whole openpersist server already runs, [set its address and key](docs/start.md#on-a-server-that-already-runs), and install nothing.

Then, in a second window:

- **Connect an agent that you like.** `openpersist connect opensky` does it, and [eleven more](docs/agents.md) work the same way. So do [Pipecat, LiveKit, Strands and OpenAI's Agents SDK](docs/frameworks.md), with a changed address.
- **Or build your own.** The [quick start](docs/start.md) has a first program to copy.
- **Or let your coding agent build it.** `openpersist skill`, in your project's folder, teaches [Claude Code, Codex, Gemini, Grok Build and Hermes](docs/coding-agents.md) how.
- **Or keep the app you have.** If it uses OpenAI's Realtime API, [change the address, the key and the model's name](docs/protocol.md#with-openais-package).

| Your computer | Model |
| --- | --- |
| NVIDIA card with 16 GB, or a Mac with 24 GB | `gemma-4-12b` |
| NVIDIA card with 8 GB, or a Mac with 16 GB | `gemma-4-e4b` |
| Anything smaller, or a card from AMD or Intel | `gemma-4-e2b` |

All three see, hear and call your functions. `openpersist up --model NAME` takes another one, and `openpersist up --help` lists the rest. Nothing is downloaded twice. If you already have a model as a `.gguf` file with its `mmproj` file beside it, give its path to `--model`, and give your own llama.cpp to `--llama-server`. On an RTX 4080 with `gemma-4-12b`, a function call begins about 0.2 seconds after a new picture and a request, and an answer to speech is complete about 0.6 seconds after the pause was noticed (medians of `evals/speed.py`). That takes 10.4 GB of the card's memory. With less than 11 GB free when it starts, it says so and takes a slower way that needs 9 GB. On a MacBook with an M2 Pro chip and 16 GB, with `gemma-4-e4b`, a call begins after about 1.1 seconds, and an answer to speech is complete about 1.5 seconds after the pause. Nearly all of the wait for a call is the model reading the new picture.

Everything stays on your computer. Sessions are saved in one file, without pictures or recordings.

For several sessions at once, [point it at vLLM](docs/models.md#a-model-server-that-already-runs).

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

The client connects again by itself. `OPENPERSIST_SERVER` and `OPENPERSIST_KEY` say where to and with which key. Web pages have [a client of their own](docs/web.md), which does the same in JavaScript. For other languages, [the connection](docs/protocol.md) is a WebSocket with JSON events.

`examples/talk.py` is a larger example: it shows the model a browser window, lets it hear you, and carries out what it asks for. It needs a model that takes audio, such as Gemma 4 12B.

```
pip install -e '.[browser]' && playwright install chromium
python -m http.server 8000 --bind 127.0.0.1 --directory examples      # in a second terminal
python examples/talk.py http://127.0.0.1:8000/demo.html --mic --model gemma-4-12b
```

## How it works

![Your app sends video, sound and text over one open connection. The model's words and function calls come back the same way.](docs/how-it-works.svg)

| Part | Where | What it does |
| --- | --- | --- |
| Client | `src/openpersist/client/session.py`, `tools.py` | Stays connected, calls your functions, reports their results |
| Client for web pages | `web/openpersist.js` | The same in a browser, with its camera and microphone |
| Session service | `src/openpersist/server/conversation.py`, `audio.py` | Takes frames, sound and text, and decides when the model answers and what it is shown |
| Saved session | `src/openpersist/server/store.py` | Logs what was said and done, in one file. Frames and recordings are never saved |
| Models | `src/openpersist/server/models.py`, `engine.py` | Which models there are. The only code that knows about vLLM and llama.cpp |
| Everything on one computer | `src/openpersist/server/local.py` | `openpersist up`: fetches and runs llama.cpp and a model |
| Door | `src/openpersist/server/door.py` | Who may connect. Everyone on this computer, unless a service built around this one brings its own |

[The documentation](docs/README.md) has the rest: a [quick start](docs/start.md), [how it works](docs/how-it-works.md), [open source agents](docs/agents.md), [models](docs/models.md) and [every event](docs/protocol.md).

## Develop

```
pip install -e '.[dev]'
playwright install chromium
ruff check . && ruff format --check .
pytest
```

They use a scripted model, so they need no GPU. [CONTRIBUTING.md](CONTRIBUTING.md) says how to send a change.

## Licence

Apache 2.0, see [LICENSE](LICENSE). The adapter in `evals/freefall` changes files of Freefall, which has [its own](evals/freefall/LICENSE).
