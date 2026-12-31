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
| `watch(source)`, `see(picture)` | Show it frames, all the time or one by one: a video, canvas or image element. `watch` also takes a camera or shared screen, or a function, and `see` a data URL or the bytes of a JPEG or PNG. `watch(source, { every: 2 })` looks every 2 seconds |
| `listen(stream)` | Let it hear a stream, or the microphone if you give none |
| `speak()` | Play its answers aloud. Needs a `voice` in `connect`, and a click before it, like `listen` |
| `hear(pcm)` | Let it hear other sound: 16-bit mono samples, 24,000 a second unless you set `rate` in `connect` |
| `say(text)`, `ask(text)` | Tell it something in writing; `ask` waits for the answer. Both take `{ pictures: [...] }`, and `say` also `{ answer: false }`, which asks for no answer yet |
| `answer()`, `stop()` | Ask for an answer now, or stop the one being written and all calls that have not begun |
| `change(instructions)` | Give it a new job partway through |
| `on(type, listener)` | Hear every event of [the connection](protocol.md); `disconnected` and `connected` are around a break, and `closed`, with an `error`, means the session can't go on |
| `live.id`, `close()` | Leave, and pick the session up later with `connect({ session: id })` |

With `voice: "F1"` in `connect`, answers come as speech, and `await live.speak()` plays them. It stops when someone talks over it. Browsers filter their own sound out of the microphone, so loudspeakers work. We have not measured how well. [The voices](protocol.md#speech-out)

With `duplex: true`, speaking doesn't stop the model. What is said joins the answer, and is answered while your functions still run. [How it works](protocol.md#talking-over-the-model)

With `notes: false` in `connect`, the model doesn't read [our notes on when to act and when to wait](protocol.md#notes-to-the-model).

With `early: 0.3` in `connect`, the model can also call your functions while someone is still speaking. [How it works](protocol.md#acting-while-someone-speaks)

Half a second of silence ends what was said. `pause: 1` makes that a second, and with `pause: null` only `answer()` starts an answer. A tool with `once: true` reports something the model sees, [once each time that becomes true](python.md#once-for-each-time). The model doesn't wait for one with `background: true`, and [is told once it has ended](python.md#let-something-run-in-the-background). One with `aims: true` takes a place on the screen as `x` and `y`, from 0 to 1000, and [only runs if the screen hasn't changed there](python.md#click-where-the-model-says). `aims: [1280, 720]` asks for pixels of a picture that large.

If someone speaks up while several calls wait for their turn, those that have not begun are not carried out, and the model decides again.

`oneAtATime: true` and `screens: 1` do [the same as in Python](python.md#connect).

The server finds out by itself which language is spoken. If you know it, say so with `language: "de"`. That helps if the server has [a speech model of its own](models.md#write-speech-down-while-it-is-spoken), as `openpersist up` does, and is ignored otherwise.

`run` gets the arguments as one object. What it returns is what the model learns, and if it throws, the model is told `failed: ...`. For something that your backend does, let `run` call it with `fetch`.

Without `model`, you get the server's first one. `watch`, `listen` and `speak` return a function that stops them. The page connects again by itself after a break of up to a day, and what was said in its last minute is heard then.

## Without a browser

The same file runs in Node 22 or newer. Electron's main process is built on Node too, but we haven't tried it there yet. There is no camera or microphone there, so give it bytes:

```js
live.watch(async () => (await takeScreenshot()).toJPEG(80)); // a JPEG or PNG
await live.hear(samples); // 16-bit mono sound, in small pieces as it comes in
```

It has to know that it is a module: name it `openpersist.mjs`, or set `"type": "module"` in your `package.json`. It goes over a WebSocket there.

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

**Hand the page only what is in `value`**, the text that begins with `ek_`, and not the whole answer. In Python, one call does it, with `OPENPERSIST_SERVER` and `OPENPERSIST_KEY` set:

```python
openpersist.short_key()  # "ek_..."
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

Our tests pass in Chromium and Firefox. In WebKit, which Safari is built on, all pass but one: its Linux version garbles silence over WebRTC. Safari itself is not tested yet.
