# From a web page

`web/openpersist.js` is the client for browsers. It is one file without dependencies: copy it next to your page.

```js
import { connect } from "./openpersist.js";

const live = await connect({
  server: "wss://live.example.com",
  model: "gemma-4-12b",
  key: async () => (await fetch("/live-key", { method: "POST" })).text(), // from your own backend, see below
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
live.watch(videoElement); // or a canvas, a camera, a shared screen
await live.listen(); // the microphone; call it after the user pressed something
console.log(await live.ask("Who is there?"));
```

| | |
| --- | --- |
| `watch(source)`, `see(picture)` | Show it frames, all the time or one by one |
| `listen(stream)` | Let it hear a stream, or the microphone if you give none |
| `say(text)`, `ask(text)` | Tell it something in writing; `ask` waits for the answer |
| `answer()`, `stop()` | Ask for an answer now, or stop the one being written |
| `change(instructions)` | Give it a new job partway through |
| `on(type, listener)` | Hear every event of [the connection](protocol.md); `disconnected` and `connected` are around a break, and `closed` means the session can't go on |
| `live.id`, `close()` | Leave, and pick the session up later with `connect({ session: id })` |

`watch` and `listen` return a function that stops them. The page connects again by itself after a break.

## Keys

Anyone can read what a page holds, so it must not hold your lasting key. Your backend asks for a short-lived one each time the page connects:

```
curl -X POST "https://live.example.com/v1/realtime/client_secrets?seconds=60" -H "Authorization: Bearer $OPENPERSIST_KEY"
{"value": "ek_...", "expires_at": 1798012345}
```

- It lasts 60 seconds unless you say otherwise, from 10 to 3600. A session that is already open goes on after that.
- It can only open sessions, and those count as yours. So check who is asking before you hand one out.
- It opens any of your sessions whose id the page knows, so don't show one user the session id of another.
- Revoking the lasting key also ends the sessions opened with keys made from it.

`key` is a function because every new connection needs a fresh one. OpenAI's names are used here too, but a request takes its settings from the address and not from a body.

A server without keys, such as the one on your own computer, refuses all web pages except those named in `ORIGINS`. Otherwise any site you visit could use it.

## Try it

```
ORIGINS=http://localhost:8000 docker compose up --wait
python examples/web.py
```

Then open http://localhost:8000. The page shows the model your camera, and the model can change the colour of a lamp. With a model that hears, such as Gemma 4 12B, you can also speak to it. `examples/web.py` shows the backend's part.

Only Chromium is tested so far.
