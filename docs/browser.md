# The browser agent

A ready-made app on top of openpersist: you give the model a page and a goal, and it controls one browser window until it is done. It has its own kind of session (`&app=browser`), which holds the model to a few actions, stops it from pressing one spot again and again, and turns old screens into notes.

Install it with what it needs for a browser, also if you have openpersist already:

```
uv tool install "openpersist[browser]" --with-executables-from playwright
playwright install chromium
```

Start a server with the model that it was made for:

```
openpersist up --model qwen3.5-9b
```

Then, in a second window:

```
git clone https://github.com/Kickass-Labs/openpersist
cd openpersist
uv run --no-project python -m http.server 8000 --bind 127.0.0.1 --directory examples      # leave it running, and go on in a third window
openpersist http://127.0.0.1:8000/demo.html "Export the report, then download it once it is ready."
```

It takes the server's first model. For another one, add `--model NAME`. For a server somewhere else, set `OPENPERSIST_SERVER` and `OPENPERSIST_KEY`.

Add `--record videos` to save a video of the window. It shows everything on the page, so treat it like a screenshot of your screen.

A press on something like Buy, Delete or Submit waits for your yes in the terminal. This is a check on the words of the button, so it can miss a badly labelled one. Don't point it at accounts you can't afford to have clicked around in.

## When something breaks

The goal, notes, actions and results are saved as they happen. If the connection drops or the server restarts, the client connects again by itself and the session goes on with a fresh look at the screen. An action whose result never arrived is not sent again: the client says how it went, or the model is told to check the screen first.

The client prints the session's id when it starts. If the client itself was closed, pick the session up in a new window:

```
openpersist http://127.0.0.1:8000/demo.html --session ID
```

The new window opens on the page you name, not where the old one was.

## Its connection

One WebSocket at `/v1/realtime?model=qwen3.5-9b&app=browser`, with JSON events. Add `&session=ID` to pick up a saved session, and send the key, if the server needs one, as `Authorization: Bearer KEY`.

| You send | Meaning |
| --- | --- |
| `session.update` with `session.instructions` | Sets the goal, or changes it partway through |
| `input_image_buffer.append` with `image`, a JPEG or PNG data URL | A new frame. Older frames not yet looked at are skipped |
| `conversation.item.create` with a `function_call_output` item | The result of an action: `ok` if it worked, or what went wrong. The model sees the text. Send a new frame after it |

| You receive | Meaning |
| --- | --- |
| `session.created` | The session is open. `instructions` is its goal, or null if it has none yet. `unconfirmed_call` is an action still waiting for its result after a break, or null. Send that result if you have it. If you send a frame first, the model is told that the result is unknown |
| `session.updated` | The goal is set |
| `response.function_call_arguments.done` | An action: `click`, `type`, `key`, `scroll` or `done`. The model waits for its result |
| `response.done` | The model looked and chose to wait |
| `error` | Something was wrong with an event, or the model server failed. The session stays open |

The server closes with code 4001 when the session was opened on another connection, and the session is saved. After any other break, connect again with the session's id.

`input_image_buffer.append` is our own addition. It works like OpenAI's `input_audio_buffer.append`.
