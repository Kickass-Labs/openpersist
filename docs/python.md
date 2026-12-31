# Python

The client connects your Python program to a model. It stays connected, calls your functions and reports their results.

```
pip install openpersist
```

```python
import openpersist

# inside an async function
async with openpersist.connect(
    "gemma-4-12b", instructions="You run the front desk.", tools=[open_door]
) as live:
    live.watch(openpersist.screen)
    live.listen()
    print(await live.ask("What do you see?"))
```

It needs Python 3.11 or newer. New here? Start with the [quick start](start.md), which has a program you can run.

## Connect

`openpersist.connect(model, ...)` opens a session, and leaving the `async with` closes it. It goes inside an `async` function. Without a name, you get the server's first model.

| Setting | Meaning |
| --- | --- |
| `instructions` | What the model's job is, and how it should answer. Always set them: without, it may just repeat what it hears |
| `tools` | Your functions |
| `server` | The address. Without it, `OPENPERSIST_SERVER`, or else `ws://127.0.0.1:8080` |
| `key` | Without it, `OPENPERSIST_KEY`. A server on your own computer needs none |
| `session` | The id of an earlier session, to pick it up, or [a file to keep it in](#pick-a-session-up-again) |
| `transport` | `"webrtc"` goes [over WebRTC](#over-webrtc). A WebSocket if you leave it out |
| `rate` | Samples a second of the sound you send: 8,000, 16,000, 24,000 or 48,000. 24,000 if you leave it out |
| `pause` | Seconds of silence that end what was said. 0.5 if you leave it out. With `None`, only `answer()` starts an answer |
| `early` | Lets the model call your functions while someone is still speaking. It is asked again after this many seconds of new speech, such as 0.3. Off if you leave it out. [How it works](protocol.md#acting-while-someone-speaks) |
| `language` | The language that is spoken, such as `"de"`. If you leave it out, the server finds out by itself. It only counts on a server with [a speech model of its own](models.md#write-speech-down-while-it-is-spoken), as `openpersist up` has |
| `one_at_a_time` | With `True`, the model calls one function, sees what came of it, and only then calls the next. Each call then begins sooner |
| `screens` | How many of the last screens the model sees while it works through several steps. Up to 6 if you leave it out. With `1`, Gemma 4 12B clicks more exactly and each step is sooner, but it forgets what is no longer on the screen |
| `notes` | With `False`, the model doesn't read [our notes on when to act and when to wait](protocol.md#notes-to-the-model) |
| `duplex` | With `True`, speaking or `say` doesn't stop the model. [Talk over it](#talk-over-it) |
| `voice` | Answers come as speech, such as with `"F1"`. [Let it speak](#let-it-speak) |
| `temperature` | 0 to 2. It is 0 if you leave it out |
| `reasoning` | How much the model thinks before it answers: `"low"`, `"medium"` or `"high"`. That takes seconds. If you leave it out, it thinks as little as it can |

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
- **What you return is what the model learns.** Return a short text that says what happened. Anything else becomes JSON, and nothing becomes `ok`. The model gets at most 20,000 characters, and is told if yours was longer.
- **An error is told to the model** as `failed: ...`, so it can try something else. Your program goes on.
- **`async` or not:** both work. An ordinary function runs in a thread, so slow code doesn't hold up the session.
- **One at a time:** calls run one after another, in the order the model made them. The model waits for them, except for those [in the background](#let-something-run-in-the-background).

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

The model asks and your code acts, so put your checks in the function. If something can't be undone, ask the person there, and return `refused by the user` if they say no. The function may wait for them.

### Let something run in the background

While a function runs, the model waits. It sees nothing new and can't act on what you say. For something that takes longer than a few seconds, such as a download, a search or a phone call, mark it with `background`:

```python
@openpersist.background
async def render(film: str) -> str:
    """Renders a film. This takes minutes."""
```

The model is told `started, and it runs in the background. You are told when it has ended`, and goes on seeing, hearing and calling your other functions. When it has ended, a message from the app says what it returned, and the model answers.

- **To let it be stopped,** give the model a second function that stops it. It runs right away.
- **The same call twice** doesn't start it twice while it is running.
- **`ask` doesn't wait for it.** It returns what the model says after the start.
- **It ends with your program.** The model isn't told that, also if you pick the session up again.

### Click where the model says

Mark a function that takes a place on the screen with `aims`:

```python
@openpersist.aims
def click(x: int, y: int) -> str:
    """Clicks at a place on the screen."""
```

Your function gets `x` and `y` from 0 to 1000. [Some models](models.md#where-a-model-clicks) click more exactly in pixels, so openpersist asks those for pixels and converts them.

Your function doesn't run if the screen has changed at that place since the model decided, or if the row it is in has moved. The model hears so and looks again. After two such refusals in a row, the next call runs anyway, because some things on a screen never rest.

To choose for yourself, give a size: with `@openpersist.aims(size=(1280, 720))`, every model is asked for pixels of a picture that large, and your function gets them as they are. `size=(1000, 1000)` always asks for 0 to 1000. A description of your own for `x` or `y` also turns the choice off.

## Show it something

```python
live.watch(openpersist.screen)
```

`watch` keeps showing it what a function returns, but only when it has changed. It looks twice a second, or as often as you say: `every=2` is every two seconds. `openpersist.screen` is one for the main screen of this computer. After your functions ran, the model always gets a fresh picture.

For a camera, install `openpersist[camera]`:

```python
live.watch(openpersist.camera())
```

`camera(1)` is the second camera of your computer, and `camera("rtsp://...")` one in your network. It always gives the newest frame, and connects again by itself.

For a window or anything else, give it a function of your own. It takes no arguments and returns a JPEG or PNG as `bytes`. A picture about 1,280 wide is a good size: larger ones take longer and rarely help.

On a Mac, allow your terminal under System Settings > Privacy & Security > Screen Recording, and then open the terminal again.

`await live.see(picture)` shows a single frame, if you would rather decide when.

If your function fails once, that picture is left out and the session goes on.

### Let it speak up by itself

Tell it what to watch for. It then looks at each change and stays silent until there is something to say or do:

```python
live.watch(camera)
await live.say("Watch the door. Tell me each time someone comes, and stay silent in between.")
async for event in live:
    if event["type"] == "response.output_text.done":
        print(event["text"])
        await live.answer()  # go on watching
```

Say "each time". With "when someone comes", it may report only the first one. Try it with your model first: on a test screen, `gemma-4-12b` always reported what it was asked to report once, but nothing when asked for "each time". For a model like that, use [`once`](#once-for-each-time).

Once it has said something, it stops watching. `live.answer()` lets it go on. Don't use `say` there: the model replies to each one, and never goes quiet.

A real camera is never quite still, so the model may act more than once for the same visitor. Give it a second function for when the visitor has left, and let the first one refuse until that was called or some minutes have passed. A fixed pause alone also hides the next visitor.

#### Once for each time

Models are bad at this. In our tests on real video, one reported the same visitor again and again, and another only the first. So let the session keep count, and mark the function with `once`:

```python
@openpersist.once
def arrived() -> str:
    """Someone is at the door."""
    return "noted"
```

With it, `gemma-4-12b` and `qwen3.5-9b` each reported 22 of 22 visits in our test exactly once. The model now says at each look whether that is so, which takes 0.1 to 0.2 s longer. Your function runs when it becomes so, and again only after it was not so for a second. Until the session ends, the model goes on watching, also after it has said something.

- **Describe what can be seen in one picture:** "Someone is at the door", not "Someone came to the door".
- **Arguments:** those with fixed choices (`Literal` or `bool`) count, so `step("pouring")` and `step("stirring")` are two different things. Others don't.
- **The model isn't told** what the function returns, nor how often it ran. Count in your program.
- **It is only as good as the model's eyes.** If the model misses a visitor for more than a second, your function runs again. Things that are harder to see, such as whether tea is being poured or only stirred, still come more than once.
- **It also reports what is so at the start.** A function for "Nobody is there" runs at once if the room is empty.

## Over WebRTC

`connect(..., transport="webrtc")` sends the screen as real video, 10 pictures a second, and the sound compressed. All else stays as it is. On a slow upload, the model sees what your function changed [much sooner](web.md#over-webrtc).

Your program needs `openpersist[webrtc]`, and [so does the server](server.md#webrtc). Where WebRTC can't connect, the session goes on over a WebSocket by itself, and `live.transport` says which one is in use.

## Let it hear you

```python
live.listen()
```

That is the microphone, until the session ends. A pause in what you say starts an answer. It needs a model that takes sound, and says so at once if this one doesn't. `python -m sounddevice` lists the microphones, and `listen` takes the number or the name of one. On Linux, it needs `sudo apt install libportaudio2`.

If someone speaks up while several calls wait for their turn, those that have not begun are not carried out, because it may be "stop". The model hears so, and decides again with what was said.

For sound from somewhere else, such as a phone call, send it yourself: `await live.hear(pcm)` takes 16-bit mono samples. Send them as they come in, in small pieces of about 100 ms. A recording that stops right after the last word has no pause, so send 1.5 seconds of silence after it: `await live.hear(bytes(72_000))`.

## Let it speak

```python
async with openpersist.connect(instructions="...", voice="F1") as live:
    live.listen()
    live.speak()
```

That plays the answers over the loudspeakers until the session ends. `F1` to `F5` are higher voices, and `M1` to `M5` lower ones. `python -m sounddevice` lists the devices, and `speak` takes the number or the name of one.

It stops as soon as someone talks over it, and the model learns how much of its answer was heard. **Use headphones:** the microphone hears the loudspeakers too, and the model would interrupt itself. In [a web page](web.md) you don't need them.

To play the sound yourself, such as in a phone call, leave out `speak` and take it from the `response.output_audio.delta` events. [What to do when someone speaks](protocol.md#speech-out).

Answers are read out as the model writes them, so ask for plain sentences in `instructions`. It needs a server [with a voice](models.md#say-the-answers-aloud), as `openpersist up` has.

## Talk over it

Normally, speaking stops the model, and it starts over with what you said. With `duplex=True` it doesn't stop:

- Say "make it Wednesday" while it writes, and it goes on with that.
- Ask something while one of your functions runs, and it answers. The function runs on.
- Ask something in the middle of a job, and it answers, then goes on with the job.
- With a voice, it falls silent when you speak. If that was only a cough, it goes on where it was.

Calls that wait for their turn when you speak are not carried out, because it may be "stop". The model decides again. [How it works](protocol.md#talking-over-the-model)

## Talk to it in writing

| | |
| --- | --- |
| `await live.ask(text)` | Says something, waits until the model has made all its calls, and returns its answer |
| `await live.say(text)` | Says something and doesn't wait. With `answer=False`, it doesn't ask for an answer either |
| `await live.answer()` | Asks for an answer now |
| `await live.stop()` | Stops the answer that is being written, and all calls that have not begun |
| `await live.change(instructions)` | Gives it a new job partway through |

`ask` and `say` also take pictures: `await live.ask("What is this?", photo)`.

### Read what someone types

`live.read()` passes on each line that is typed into the terminal, until the session ends. Don't use `input()` for that: it holds up Ctrl+C.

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

`response.done` has the whole answer: `event["response"]["output"]` lists its messages and calls, and `event["response"]["status"]` says how it ended.

[The connection](protocol.md) lists the events. You don't have to read them: your functions are called either way.

## Pick a session up again

After a break of up to a day, the client goes on by itself. `async for event in live` gives you `disconnected` and `connected` around it. To go on in another program, or after yours was closed, keep `live.id`:

```python
async with openpersist.connect("gemma-4-12b", tools=[open_door], session=saved_id) as live:
    ...
```

Or let a file keep it. The first time, this starts a session, and after that your program goes on in the same one:

```python
async with openpersist.connect(tools=[open_door], session=Path("door.session")) as live:
    ...
```

If the server doesn't know that session any more, a new one begins. `Path` is from `pathlib`.

It has to be the same model. The instructions and what was said are still there. Your functions have to be given again, because they are in your program.

`openpersist.SessionError` means that a session can't start or go on, and `openpersist.DeviceError` that the screen or the microphone can't be used. The text says why, and [fix a problem](problems.md) says what to do.

## Larger examples

- `examples/thermostat.py` is the smallest app.
- `examples/browser.py` is [an agent with a goal in a browser window](browser.md).
- `examples/talk.py` shows the model a browser window, lets it hear you, and carries out what it asks for.
- `examples/home.py` watches a camera in Home Assistant, and tells an automation there each time someone comes.
