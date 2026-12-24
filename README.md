# OpenPersist

Live sessions for open models. Video, audio and text stream in over one open connection. Text and calls to your own functions stream out. You pick the model by name, and your app stays the same when you pick another.

- **Sessions survive.** If a server or the connection breaks, the session goes on where it was. No call is lost, and none is carried out twice.
- **OpenAI's Realtime format.** Its official clients work with only the address changed.
- **Yours to run.** One command on your own GPU, or the model on a rented one and the rest wherever you like.

It is early. The connection may still change, and there is no speech out yet.

## Use a server that is already running

You need its address, a key if it asks for one, and Python 3.11 or newer. The client is small and needs no GPU, no Docker and no database.

```
pip install git+https://github.com/Kickass-Labs/openpersist
export OPENPERSIST_SERVER=wss://live.example.com
export OPENPERSIST_KEY=...
python examples/thermostat.py gemma-4-12b
```

Then go on to [build with it](#build-with-it). Does your app already talk to OpenAI's Realtime API? Change its address and key, and [see what differs](docs/protocol.md#where-we-differ-from-openai).

## Run it yourself

One command runs everything on your own computer: Windows or Linux with a graphics card, or a Mac with an Apple chip. You need Python 3.11 or newer, and nothing else. The one that comes with Apple's developer tools is 3.9, which is too old.

1. Get the code.

   ```
   git clone https://github.com/Kickass-Labs/openpersist
   cd openpersist
   ```

2. Install it.

   On a Mac or Linux:

   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e '.[server]'
   ```

   On Windows, in PowerShell:

   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -e '.[server]'
   ```

   If PowerShell says that running scripts is disabled, run `Set-ExecutionPolicy -Scope Process RemoteSigned` in that window and try again.

3. Start it, and leave the window open.

   ```
   openpersist up
   ```

   The first start downloads [llama.cpp](https://github.com/ggml-org/llama.cpp) and a model that suits your computer, 4 to 8 GB. It then prints the model's name.

4. In a second window, run the smallest example, in which the model turns up the heating. Go to the same folder there and run the line with `activate` again.

   ```
   python examples/thermostat.py
   ```

| Your computer | Model |
| --- | --- |
| NVIDIA card with 16 GB, or a Mac with 24 GB | `gemma-4-12b` |
| NVIDIA card with 8 GB, or a Mac with 16 GB | `gemma-4-e4b` |
| Anything smaller, or a card from AMD or Intel | `gemma-4-e2b` |

All three see, hear and call your functions. `openpersist up --model NAME` takes another one, and `openpersist up --help` lists the rest. Nothing is downloaded twice. If you already have a model as a `.gguf` file with its `mmproj` file beside it, give its path to `--model`, and give your own llama.cpp to `--llama-server`. On an RTX 4080 with `gemma-4-12b`, a function call begins about 0.2 seconds after a new picture and a request, and an answer to speech is complete about 0.6 seconds after the pause was noticed (medians of `evals/speed.py`). That takes 10.4 GB of the card's memory. With less than 11 GB free when it starts, it says so and takes a slower way that needs 9 GB. On a MacBook with an M2 Pro chip and 16 GB, with `gemma-4-e4b`, a call begins after about 1.1 seconds, and an answer to speech is complete about 1.5 seconds after the pause. Nearly all of the wait for a call is the model reading the new picture.

Everything stays on your computer. Sessions are saved in one file, without pictures or recordings.

### With Docker, for several sessions at once

vLLM answers several sessions faster than llama.cpp. It needs an NVIDIA GPU with 16 GB of memory and Docker with GPU support. The first start downloads about 20 GB.

```
docker compose up --wait
```

`docker compose down` stops it. Saved sessions stay in the `sessions` volume.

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
    live.watch(camera_frame)  # a function that returns a JPEG or PNG
    await live.hear(pcm)  # 16-bit mono sound; a pause in speech starts an answer
    print(await live.ask("Who is there?"))  # or in writing, and wait for the words

    async for event in live:  # everything, as it happens
        ...
```

| | |
| --- | --- |
| `watch(function)`, `see(picture)` | Show it frames, all the time or one by one |
| `hear(pcm)` | Let it hear |
| `say(text)`, `ask(text)` | Tell it something in writing; `ask` waits for the answer |
| `answer()`, `stop()` | Ask for an answer now, or stop the one being written |
| `change(instructions)` | Give it a new job partway through |
| `live.id` | Keep this, and `connect(..., session=id)` picks the session up in another program |

The client connects again by itself. `OPENPERSIST_SERVER` and `OPENPERSIST_KEY` say where to and with which key. Web pages have [a client of their own](docs/web.md), which does the same in JavaScript. For other languages, [the connection](docs/protocol.md) is a WebSocket with JSON events.

`examples/talk.py` is a larger example: it shows the model a browser window, lets it hear you, and carries out what it asks for. It needs a model that takes audio, such as Gemma 4 12B.

```
pip install -e '.[browser]' sounddevice && playwright install chromium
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
pip install -e '.[server,dev]'
playwright install chromium
ruff check . && ruff format --check .
pytest
```

They use a scripted model, so they need no GPU.

## Licence

Apache 2.0, see [LICENSE](LICENSE). The adapter in `evals/freefall` changes files of Freefall, which has [its own](evals/freefall/LICENSE).
