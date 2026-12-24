# Python

The client connects your Python program to a model. It stays connected, calls your functions and reports their results.

```
pip install git+https://github.com/Kickass-Labs/openpersist
```

```python
import openpersist

# inside an async function
async with openpersist.connect(
    "gemma-4-12b", instructions="You run the front desk.", tools=[open_door]
) as live:
    live.watch(camera_frame)
    print(await live.ask("Who is there?"))
```

It needs Python 3.11 or newer. New here? Start with the [quick start](start.md), which has a program you can run.

## Connect

`openpersist.connect(model, ...)` opens a session, and leaving the `async with` closes it. It goes inside an `async` function. A server with only one model, such as `openpersist up`, needs no name.

| Setting | Meaning |
| --- | --- |
| `instructions` | What the model's job is, and how it should answer. Always set them: without, it may just repeat what it hears |
| `tools` | Your functions |
| `server` | The address. Without it, `OPENPERSIST_SERVER`, or else `ws://127.0.0.1:8080` |
| `key` | Without it, `OPENPERSIST_KEY`. A server on your own computer needs none |
| `session` | The id of an earlier session, to pick it up |
| `rate` | Samples a second of the sound you send. 24,000 if you leave it out |
| `pause` | Seconds of silence that end what was said. 0.5 if you leave it out. With `None`, only `answer()` starts an answer |
| `early` | Lets the model call your functions while someone is still speaking. It is asked again after this many seconds of new speech, such as 0.3. Off if you leave it out. [How it works](protocol.md#acting-while-someone-speaks) |

## Give it functions

A function is a plain Python function. Its docstring tells the model what it is for, and its type hints say what it takes.

```python
from typing import Annotated, Literal


async def press(
    button: Literal["red", "green"],
    seconds: Annotated[int, "How long to hold it", {"minimum": 1, "maximum": 5}] = 1,
) -> str:
    """Presses a button on the panel."""
    return "the lamp is on now"
```

- **Every argument needs a type:** `str`, `int`, `float`, `bool`, `dict`, `list`, `Literal`, or several with `|`. `Annotated` adds an explanation, and limits in the words of JSON Schema.
- **What you return is what the model learns.** Return a short text that says what happened. Anything else becomes JSON, and nothing becomes `ok`.
- **An error is told to the model** as `failed: ...`, so it can try something else. Your program goes on.
- **`async` or not:** both work. An ordinary function runs in a thread, so slow code doesn't hold up the session.
- **One at a time:** calls run one after another, in the order the model made them.

Do you need your own JSON Schema, or a function that you only know while the program runs? Use a `Tool`:

```python
press = openpersist.Tool(
    name="press",
    run=lambda x, y: panel.press(x, y),
    description="Presses a point on the panel.",
    parameters={
        "type": "object",
        "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
        "required": ["x", "y"],
    },
)
```

The model asks and your code acts, so put your checks in the function. If something can't be undone, ask the person there, and return `refused by the user` if they say no.

## Show it something

`live.watch(function)` keeps showing it what your function returns, twice a second, but only when it has changed. The function takes no arguments and returns a JPEG or PNG as `bytes`. After your functions ran, the model always gets a fresh picture.

```python
import io

from PIL import ImageGrab


def screen() -> bytes:
    file = io.BytesIO()
    picture = ImageGrab.grab().convert("RGB")
    picture.thumbnail((1280, 1280))
    picture.save(file, "JPEG")
    return file.getvalue()


live.watch(screen)
```

That needs `pip install pillow`, and on a Mac your permission to record the screen. A picture about 1,280 wide is a good size: larger ones take longer and rarely help.

`await live.see(picture)` shows a single frame, if you would rather decide when.

## Let it hear you

`await live.hear(pcm)` sends 16-bit mono sound. Send it as it comes in, in small pieces of about 100 ms. A pause starts an answer.

```python
import asyncio

import sounddevice

loop, sound = asyncio.get_running_loop(), asyncio.Queue()


def heard(data, *_) -> None:
    loop.call_soon_threadsafe(sound.put_nowait, bytes(data))


with sounddevice.RawInputStream(24_000, 2_400, channels=1, dtype="int16", callback=heard):
    while True:
        await live.hear(await sound.get())
```

That needs `pip install sounddevice`, and a model that hears. A recording that stops right after the last word has no pause, so send 1.5 seconds of silence after it: `await live.hear(bytes(72_000))`.

## Talk to it in writing

| | |
| --- | --- |
| `await live.ask(text)` | Says something, waits until the model has made all its calls, and returns its answer |
| `await live.say(text)` | Says something and doesn't wait. With `answer=False`, it doesn't ask for an answer either |
| `await live.answer()` | Asks for an answer now |
| `await live.stop()` | Stops the answer that is being written |
| `await live.change(instructions)` | Gives it a new job partway through |

`ask` and `say` also take pictures: `await live.ask("What is this?", photo)`.

## Follow what happens

`async for event in live` gives you everything as it happens, starting with what came before you began to read. Each event is a dictionary:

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

[The connection](protocol.md) lists all events. You don't have to read them: your functions are called either way.

## Pick a session up again

After a break, the client goes on by itself. To go on in another program, or after yours was closed, keep `live.id`:

```python
async with openpersist.connect("gemma-4-12b", tools=[open_door], session=saved_id) as live:
    ...
```

It has to be the same model. The instructions and what was said are still there. Your functions have to be given again, because they are in your program.

`openpersist.SessionError` means that a session can't start or go on. Its text says why, and [fix a problem](problems.md) says what to do.

## Larger examples

- `examples/thermostat.py` is the smallest app.
- `examples/talk.py` shows the model a browser window, lets it hear you, and carries out what it asks for.
