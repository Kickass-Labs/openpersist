# From a web page

`openpersist.js` is the client for browsers, one file without dependencies. `openpersist docs` says where it is on your computer, and [it is here too](https://github.com/Kickass-Labs/openpersist/blob/main/web/openpersist.js). Copy it next to your page.

```js
import { connect } from "./openpersist.js";

const live = await connect({
  server: "wss://live.example.com",
  model: "gemma-4-12b",
  key: async () => (await fetch("/live-key", { method: "POST" })).text(), // only the "ek_..." itself, see below
  instructions: "You run the front desk.",
  tools: [
    {
      name: "open_door",
      description: "Opens the door of a room.",
      parameters: { type: "object", properties: { room: { type: "string" } }, required: ["room"] },
      run: async ({ room }) => "it is open",
    },
  ],
});
live.on("response.output_text.delta", ({ delta }) => console.log(delta));
live.on("error", ({ error }) => console.log(error.message)); // also says when the model is still starting
live.watch(videoElement); // or a canvas, a camera, a shared screen
await live.listen(); // the microphone; call it after the user pressed something
console.log(await live.ask("Who is there?"));
```

| | |
| --- | --- |
| `watch(source)`, `see(picture)` | Show it frames, all the time or one by one: a video, canvas or image element. `watch` also takes a camera or shared screen, or a function, and `see` a data URL. `watch(source, { every: 2 })` looks every 2 seconds |
| `listen(stream)` | Let it hear a stream, or the microphone if you give none |
| `say(text)`, `ask(text)` | Tell it something in writing; `ask` waits for the answer. Both take `{ pictures: [...] }`, and `say` also `{ answer: false }`, which asks for no answer yet |
| `answer()`, `stop()` | Ask for an answer now, or stop the one being written and its calls that have not begun |
| `change(instructions)` | Give it a new job partway through |
| `on(type, listener)` | Hear every event of [the connection](protocol.md); `disconnected` and `connected` are around a break, and `closed`, with an `error`, means the session can't go on |
| `live.id`, `close()` | Leave, and pick the session up later with `connect({ session: id })` |

With `early: 0.3` in `connect`, the model can also call your functions while someone is still speaking. [How it works](protocol.md#acting-while-someone-speaks)

Half a second of silence ends what was said. `pause: 1` makes that a second, and with `pause: null` only `answer()` starts an answer. A tool with `once: true` reports something the model sees, [once each time that becomes true](python.md#once-for-each-time). One with `background: true` may take long: the user can go on talking, and the model says when it is done. [How it works](python.md#functions-that-take-long) Computing that keeps the page itself busy belongs in a worker, because the session runs in the page too.

The server finds out by itself which language is spoken. If you know it, say so with `language: "de"`. That helps if the server has [a speech model of its own](models.md#write-speech-down-while-it-is-spoken), as `openpersist up` does, and is ignored otherwise.

`run` gets the arguments as one object. What it returns is what the model learns, and if it throws, the model is told `failed: ...`. For something that your backend does, let `run` call it with `fetch`.

Without `model`, you get the server's first one. `watch` and `listen` return a function that stops them. The page connects again by itself after a break.

## Over WebRTC

`connect({ transport: "webrtc", ... })` opens the same session over WebRTC. The screen or camera then goes out as real video and the microphone as compressed sound. All else stays as it is.

| | WebSocket, the default | WebRTC |
| --- | --- | --- |
| Good for | Most apps | Weak Wi-Fi and slow uploads |
| Picture | A sharp JPEG every 0.5 s | Video, 10 frames a second; softer for a moment when the whole screen changes |
| Works | Wherever `https` does | Where the network lets UDP through |

From our own test on a made-up line, with a 1280x720 screen full of text. It is the time from the moment a function is done until the model is asked with the new screen:

| Upload | What changed | WebSocket | WebRTC |
| --- | --- | --- | --- |
| 5 Mbit/s | One line | 0.24 s | 0.05 s |
| | The whole screen | 0.23 s | 0.12 s |
| 2 Mbit/s, 1% lost | One line | 0.55 s | 0.08 s |
| | The whole screen | 0.54 s | 0.28 s |
| 1 Mbit/s, 3% lost | One line | 1.06 s | 0.12 s, once 0.6 s |
| | The whole screen | 1.05 s | 0.65 s, once 1.8 s |

`evals/lines.py` repeats it.

Where WebRTC can't connect, the page goes on over a WebSocket by itself, after about 6 seconds, or at once if the server has no WebRTC. `live.transport` says which one is in use. When a connection breaks without a word, the page notices after about 3 seconds and connects again.

The server needs [one more package and a way in for UDP](server.md#webrtc). OpenAI's own package for web pages, `@openai/agents-realtime`, works too: give its `OpenAIRealtimeWebRTC` `https://YOUR-SERVER/v1/realtime/calls?model=NAME` as `baseUrl`.

## Keys

Anyone can read what a page holds, so it must not hold [the key of your server](server.md#put-it-on-the-internet). Your backend asks for a short-lived one each time the page connects:

```
curl -X POST "https://live.example.com/v1/realtime/client_secrets?seconds=60" -H "Authorization: Bearer $OPENPERSIST_KEY"
{"value": "ek_...", "expires_at": 1798012345}
```

**Hand the page only what is in `value`**, the text that begins with `ek_`, and not the whole answer. In Python, for example:

```python
import json
import os
import urllib.request


def live_key() -> str:
    server = os.environ["OPENPERSIST_SERVER"].replace("ws", "http", 1)  # wss://... becomes https://...
    request = urllib.request.Request(
        f"{server}/v1/realtime/client_secrets",
        method="POST",
        headers={"Authorization": f"Bearer {os.environ['OPENPERSIST_KEY']}"},
    )
    with urllib.request.urlopen(request) as answer:
        return json.load(answer)["value"]
```

- It lasts 60 seconds unless you say otherwise, from 10 to 3600. A session that is already open goes on after that.
- It can only open sessions. Check who is asking before you hand one out.
- It opens any session on the server whose id the page knows, so don't show one user the session id of another.

`key` is a function because every new connection needs a fresh one. OpenAI's names are used here too, but a request takes its settings from the address and not from a body.

A server without keys, such as the one on your own computer, refuses all web pages except those you name with `openpersist up --origin`, or in `ORIGINS` for `openpersist-server`. Otherwise any site you visit could use it.

## Try it

```
openpersist up --origin http://localhost:8000
python examples/web.py      # in a second window, from a copy of the repository
```

Then open http://localhost:8000. The page shows the model your camera, and the model can change the colour of a lamp. With a model that hears, such as Gemma 4 12B, you can also speak to it. `examples/web.py` shows the backend's part.

http://localhost:8000/listings has a function that takes 20 seconds. Hold something up, say "List this", and go on talking. A switch turns `background` off, so that you see the difference.

Our tests pass in Chromium and Firefox. In WebKit, which Safari is built on, all pass but one: its Linux version garbles silence over WebRTC. Safari itself is not tested yet.
