# The connection

One WebSocket at `/v1/realtime?model=NAME`, with JSON events. The names and shapes are those of [OpenAI's Realtime API](https://developers.openai.com/api/docs/guides/realtime-conversations), so its official clients work with only the address changed:

```python
client = openai.AsyncOpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
async with client.realtime.connect(model="gemma-4-12b") as live:
    ...
```

Our additions are `input_image_buffer.append`, for video, and `&session=ID`, which picks up a saved session. A server with only one model takes connections without `model`. If the server needs a key, send it as `Authorization: Bearer KEY`. Web pages [do it differently](web.md). `GET /v1/models` lists the models, what each takes, and under `sent_to` the other companies that get what a session on it contains.

| You send | Meaning |
| --- | --- |
| `session.update` | `instructions`, `tools` (functions with a JSON Schema), and under `audio.input`: `format`, `turn_detection` and `transcription`. Also `tool_choice` (`auto`, `none`, `required` or one function) and `max_output_tokens` |
| `input_image_buffer.append` with `image`, a JPEG or PNG data URL | A new frame. The model is shown the newest one. While it works through several steps for one request, it also sees the last two it acted on. Of older frames it knows what was said and done about them. With an `event_id`, you get `input_image_buffer.appended` once it has arrived: wait for that before you send the next one, or frames pile up on a slow line and hold up everything behind them |
| `input_audio_buffer.append` with `audio`, base64 of 16-bit mono PCM | More sound, at 24 kHz unless `format` says otherwise. A pause of half a second ends what was said and starts an answer. With `turn_detection` set to null, send `input_audio_buffer.commit` and `response.create` yourself |
| `conversation.item.create` | A `message` with `input_text` and `input_image` parts, or the `function_call_output` of a call. A message with an `id` you sent before is not added twice. To load an earlier conversation, send its `user` and `assistant` messages in order. A `system` message reaches the model as a note from the app |
| `conversation.item.delete` with `item_id` | The model no longer sees the item, also after a break. Deleting a call deletes its result. Useful for old pictures, which cost tokens in every answer |
| `conversation.item.retrieve` with `item_id` | Asks for one item |
| `response.create` | Asks for an answer: after a text message, or once every call has its result. Send in this order: the results, a frame taken after them, then this. A frame that came before a result can look to the model as if the action changed nothing. Under `response`, `instructions`, `tools`, `tool_choice` and `max_output_tokens` count for this answer only, and `metadata` comes back with it |
| `input_audio_buffer.clear` | Forgets the sound so far. If someone is speaking, the rest of what they say still counts |
| `response.cancel` | Stops the answer that is being written. If there is none, an `error` comes back with the code `response_cancel_not_active`, as at OpenAI |

| You receive | Meaning |
| --- | --- |
| `session.created`, `session.updated` | The session with all its settings. `unconfirmed_calls` are calls still waiting for a result after a break: send the results you have |
| `conversation.item.added` and `.done` | An item is saved: yours, what was said out loud, or the model's. `previous_item_id` is the one before it |
| `conversation.item.deleted`, `.retrieved` | The answers to those two requests |
| `input_audio_buffer.speech_started`, `speech_stopped`, `committed` | What the server heard. `item_id` is the item that it will be. Speaking stops an answer that is being written, unless `turn_detection.interrupt_response` is false |
| `conversation.item.input_audio_transcription.completed` | What was said, in words. It comes before the answer, because the model gets the recording and the words: it types more names right that way. This takes about 0.3 s. Set `transcription` to null for answers that start sooner, from the sound alone. A model that doesn't hear always gets the words, and only those. If a recording can't be written down, `.failed` comes instead |
| `response.created` | An answer has begun |
| `response.output_text.delta` and `.done` | The answer, as it is written and complete |
| `response.output_item.added`, then `response.function_call_arguments.delta` | The model has begun to write a call, and more of its arguments. Good for showing or preparing what comes, or for acting early, such as on each finished line of a script. At this point nothing is checked or saved. If the call is dropped, because it was wrong or the answer was stopped, `response.output_item.done` comes with the status `incomplete`, and the model never knows that it wrote it. The same goes for a call that was still being written when the connection broke. So if you acted on it, say so in a message |
| `response.function_call_arguments.done` | A call to one of your tools, complete. The arguments always fit its schema: a call that doesn't is asked for once more, and if that fails too, the answer fails |
| `response.done` | The end of an answer, with everything in `output`, and its tokens in `usage`. `status` is `incomplete` when it hit `max_output_tokens`. An empty one means the model chose to keep watching. It looks again by itself when the screen changes, or after 5 seconds. If you never showed a frame, there is nothing to watch: the model had nothing to add, and no more follows |
| `error` | Something was wrong with an event, or the model server is away. The session stays open, and an answer that waits for the model server comes once it is back |

The server closes with code 4001 when the session was opened on another connection, 4003 when the key was revoked or its hours ran out, and 4004 when the model had nothing to do for some minutes, if the service has such a limit. The session is saved, so you can open it again when you need it. After any other break, connect again with the session's id. Then send, in this order: the results you have for `unconfirmed_calls`, anything you said that was not confirmed, and the newest frame, because frames are not saved. Keep that frame up to date while you are disconnected.

## A whole session

This is all it takes in any language: a WebSocket and JSON. `>` is what you send, `<` is what comes back. Long parts are cut to `...`, and events that you can ignore are left out.

```text
connect to ws://127.0.0.1:8080/v1/realtime?model=gemma-4-12b

< {"type": "session.created", "session": {"id": "4f0c...", ...}}
> {"type": "session.update", "session": {"type": "realtime", "instructions": "You look after a house.", "tools": [{"type": "function", "name": "switch_light", "description": "Turns the light in a room on or off.", "parameters": {"type": "object", "properties": {"room": {"type": "string"}, "on": {"type": "boolean"}}, "required": ["room", "on"]}}]}}
< {"type": "session.updated", ...}

> {"type": "input_image_buffer.append", "image": "data:image/jpeg;base64,..."}
> {"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Turn on the kitchen light."}]}}
> {"type": "response.create"}
< {"type": "response.function_call_arguments.done", "call_id": "call_1...", "name": "switch_light", "arguments": "{\"room\": \"kitchen\", \"on\": true}", ...}
< {"type": "response.done", ...}

> {"type": "conversation.item.create", "item": {"type": "function_call_output", "call_id": "call_1...", "output": "done"}}
> {"type": "input_image_buffer.append", "image": "data:image/jpeg;base64,..."}
> {"type": "response.create"}
< {"type": "response.output_text.delta", "delta": "The kitchen light is on.", ...}
< {"type": "response.done", ...}
```

## Where we differ from OpenAI

An app written for OpenAI keeps working. What we don't have is left out, and everything else in the same event still applies:

- Answers come as text. An app that asks for speech gets text, and `session.updated` says `["text"]`.
- Speech is found by `server_vad`, with [Silero](https://github.com/snakers4/silero-vad), which also works in noise and far from the microphone. `threshold`, `prefix_padding_ms` and `silence_duration_ms` work as at OpenAI. An app that asks for `semantic_vad` gets that instead.
- Settings we don't know, such as `temperature` or `noise_reduction`, are named in one `error` event after the rest was applied.
- New items go at the end, whatever `previous_item_id` says.
- `usage` counts all tokens as text, because the model server does not split them.
- Answers outside the conversation (`"conversation": "none"`) are refused.

## What is saved

Instructions, tools, what was said, answers, calls and their results, each before the next step depends on it. Frames and recordings are never saved. What was said out loud is saved in words, before the answer to it.

## Long sessions

The model sees a limited part of a long session. After 60 messages, calls and results, or once the model's limit comes near, the older half drops out of what it sees. The last ten things that the user typed or said stay, up to about 4,000 letters. Say in `instructions` what must always hold.

## Known gaps

- Movement between two answers goes unseen.
- Other people talking nearby count as speech.
- If the service crashes in the moment before a recording was written down, only the fact that something was said is kept.
- There is no speech out.
