# Connect your app

You need the server's address, such as `wss://live.example.com`, and a key if it asks for one. On your own computer, [`openpersist up`](../README.md#run-it-yourself) starts a server at `ws://127.0.0.1:8080` that needs no key; give any text as the key. Keep a real key out of your code. Your app can run on a Mac, Windows or Linux.

On a Mac or Linux:

```
export OPENPERSIST_KEY=your-key
export OPENPERSIST_SERVER=wss://live.example.com
```

On Windows, in PowerShell:

```
$env:OPENPERSIST_KEY = "your-key"
$env:OPENPERSIST_SERVER = "wss://live.example.com"
```

Both last until you close the window.

There are two ways in. The model only ever asks for your functions. Your own code decides what they do, and carries them out.

## Your app already uses OpenAI's Realtime API

Change the address, the key and the model's name. The rest of your code stays.

```python
import os

import openai

client = openai.AsyncOpenAI(
    base_url=os.environ["OPENPERSIST_SERVER"].replace("ws", "http", 1) + "/v1",
    api_key=os.environ["OPENPERSIST_KEY"],
)
async with client.realtime.connect(model="gemma-4-12b") as live:
    ...
```

Answers are text and calls to your functions; there is no speech out. [Where we differ from OpenAI](protocol.md#where-we-differ-from-openai) lists the rest.

## Your app has no live connection yet

Install the client. It needs Python 3.11 or newer.

```
pip install git+https://github.com/Kickass-Labs/openpersist
```

Save this as `first.py` and run it. The model answers by calling your function.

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

The docstring tells the model what your function is for. Every argument needs a type hint.

Then show it something and let it hear you:

- `live.watch(function)` sends a picture whenever it has changed. Your function takes no arguments and returns a JPEG or PNG as `bytes`.
- `await live.hear(pcm)` sends 16-bit mono sound, at 24,000 samples a second unless you pass `rate` to `connect`. A pause in speech starts an answer. A recording that stops right after the last word has no pause, so send 1.5 seconds of silence after it: `await live.hear(bytes(72_000))`.
- `async for event in live` gives you everything as it happens, starting with what came before you began to read. Each event is a dictionary:

```python
async for event in live:
    match event["type"]:
        case "conversation.item.input_audio_transcription.completed":
            print("You said:", event["transcript"])
        case "response.output_text.delta":
            print(event["delta"], end="", flush=True)
        case "response.done":
            print()
```

[The connection](protocol.md) lists the other events. If the connection breaks, the client picks the session up again and never carries out the same call twice. `examples/talk.py` is a full app with a screen and a microphone.

## If something goes wrong

Our client says what is wrong in the last line of the error. OpenAI's package shows the number.

| What you see | What to do |
| --- | --- |
| `the model is starting or away`, and then nothing for a while | Usually the model is starting, because nobody has used it for some time. This takes 2 to 4 minutes, and the answer then comes by itself |
| `there is no server at ws://127.0.0.1:8080` | `OPENPERSIST_SERVER` is not set |
| `a working key is needed`, or `401` | The key is missing or wrong |
| `unknown model`, or `404` | The server has no model with that name. The message lists those it has, and so does `GET /v1/models` |
| `needs a type hint` | Give each argument of your function a type, such as `room: str` |
| `403` | The key has used up its hours for this month |
| `429`, `503` when connecting, or close code 1013 | Too many sessions are open, yours or everyone's. Close one, or try again later |
