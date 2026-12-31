# The connection

One WebSocket at `/v1/realtime?model=NAME`, with JSON events. The names and shapes are those of [OpenAI's Realtime API](https://developers.openai.com/api/docs/guides/realtime-conversations), so its official clients work with only the address changed:

```python
client = openai.AsyncOpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
async with client.realtime.connect(model="gemma-4-12b") as live:
    ...
```

Our main additions are `input_image_buffer.append`, for video, and `&session=ID`, which picks up a saved session. Without `model`, you get the server's first one. If the server needs a key, send it as `Authorization: Bearer KEY`. Web pages [do it differently](web.md). `GET /v1/models` lists the models, what each takes, and under `sent_to` the other companies that get what a session on it contains.

Clients can also use [WebRTC](#over-webrtc), with the same events. What a session saves is in [how it works](how-it-works.md#what-is-saved).

## With OpenAI's package

A whole program. It needs `pip install "openai[realtime]"`. In an app that you already have, only the address, the key and the model's name change.

```python
import asyncio
import json
import os

import openai

MODEL = "gemma-4-12b"  # the name that your server printed
SWITCH_LIGHT = {
    "type": "function",
    "name": "switch_light",
    "description": "Turns the light in a room on or off.",
    "parameters": {
        "type": "object",
        "properties": {"room": {"type": "string"}, "on": {"type": "boolean"}},
        "required": ["room", "on"],
    },
}
lights = {"kitchen": False}
client = openai.AsyncOpenAI(
    base_url=os.environ.get("OPENPERSIST_SERVER", "ws://127.0.0.1:8080").replace("ws", "http", 1) + "/v1",
    api_key=os.environ.get("OPENPERSIST_KEY", "none"),
)


async def main() -> None:
    async with client.realtime.connect(model=MODEL) as live:
        job = "You look after a house. Always say what you did."
        await live.session.update(session={"type": "realtime", "instructions": job, "tools": [SWITCH_LIGHT]})
        text = {"type": "input_text", "text": "Please turn on the light in the kitchen."}
        await live.conversation.item.create(item={"type": "message", "role": "user", "content": [text]})
        await live.response.create()  # nothing is answered before you ask for it
        called = False
        async for event in live:
            if event.type == "response.function_call_arguments.done":
                wanted = json.loads(event.arguments)
                lights[wanted["room"]] = wanted["on"]
                result = {"type": "function_call_output", "call_id": event.call_id, "output": "done"}
                await live.conversation.item.create(item=result)
                called = True
            elif event.type == "response.output_text.done":
                print(event.text)
            elif event.type == "response.done":
                if not called:
                    break
                called = False
                await live.response.create()  # and again once every call has its result
    print(lights)


asyncio.run(main())
```

## Where we differ from OpenAI

Most apps written for OpenAI keep working. What we don't have is left out, and everything else in the same event still applies. A value that we can't take refuses the whole event: sound that isn't `audio/pcm` at 8, 16, 24 or 48 kHz, such as a phone line's G.711, `max_output_tokens` above 4096, `instructions` of more than 20,000 characters, a `silence_duration_ms` outside 100 to 5000, a `prefix_padding_ms` above 2000, a `threshold` of exactly 0 or 1, or a `tool_choice` that names an MCP server.

- Answers come as text. An app that asks for speech gets text, and `session.updated` says `["text"]`.
- Speech is found by `server_vad`, with [Silero](https://github.com/snakers4/silero-vad), which also works in noise and far from the microphone. `threshold`, `prefix_padding_ms` and `silence_duration_ms` work as at OpenAI. An app that asks for `semantic_vad` gets that instead.
- Settings of OpenAI's that have no effect here, such as `tracing` or `noise_reduction`, are listed as `not_supported` in `session.updated`. `reasoning` is listed too if the model's server doesn't take it. Settings nobody knows, such as a misspelled one, are named in one `error` event after the rest was applied.
- The names of OpenAI's first version, such as `modalities` and `input_audio_format`, are understood too. An app that sends the header `OpenAI-Beta: realtime=v1` gets the events under their old names.
- An app that asks for one of OpenAI's models, such as `gpt-realtime`, gets the first model of your server.
- `input_image_buffer.append` also takes a JPEG or PNG in base64 without the `data:` part in front.
- A JPEG or PNG sent as a binary message counts as `input_image_buffer.append`. That is a quarter smaller than base64, and quicker. `takes_bare_pictures` in `session.created` says that a server knows this.
- New items go at the end, whatever `previous_item_id` says.
- `usage` counts all tokens as text, because the model server does not split them.
- Answers outside the conversation (`"conversation": "none"`, or an `input` or `prompt` in `response.create`) are refused.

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

## Every event

| You send | Meaning |
| --- | --- |
| `session.update` | `instructions`, `tools` (functions with a JSON Schema), and under `audio.input`: `format`, `turn_detection` and `transcription`, which takes a `language` such as `de` if the server has [a speech model of its own](models.md#write-speech-down-while-it-is-spoken) (without it, the server finds out which one is spoken). A tool with `"once": true`, which is ours, [reports something the model sees](python.md#once-for-each-time), once each time that becomes true. Also `tool_choice` (`auto`, `none`, `required` or one function), `parallel_tool_calls` (`false`: one call in each answer, which then comes sooner), `max_output_tokens`, `temperature` (0 to 2, and 0 if you leave it out), `reasoning` with an `effort` (`minimal` to `xhigh`; without it, the model thinks as little as it can), and `screens`, which is ours: how many of the last screens the model sees. `notes`, also ours, turns off [our notes to the model](#notes-to-the-model). For [speech out](#speech-out), `output_modalities` and `audio.output`, and for [talking over the model](#talking-over-the-model), `duplex`, which is ours too |
| `input_image_buffer.append` with `image`, a JPEG or PNG data URL | A new frame. The model is shown the newest one. While it works through several steps for one request, it also sees the last two to five it acted on, or fewer if you set `screens`. Of older frames it knows what was said and done about them. With an `event_id`, you get `input_image_buffer.appended` with that id as `client_event_id` once it has arrived: wait for that before you send the next one, or frames pile up on a slow line and hold up everything behind them |
| `input_audio_buffer.append` with `audio`, base64 of 16-bit mono PCM | More sound, at 24 kHz unless `format` says 8, 16 or 48. A pause of half a second ends what was said and starts an answer. With `turn_detection` set to null, send `input_audio_buffer.commit` and `response.create` yourself. For calls before the pause, see [acting while someone speaks](#acting-while-someone-speaks) |
| `conversation.item.create` | A `message` with `input_text` and `input_image` parts, or the `function_call_output` of a call, with at most 20,000 characters. A message with an `id` you sent before is not added twice. To load an earlier conversation, send its `user` and `assistant` messages in order. A `system` message reaches the model as a note from the app |
| `conversation.item.delete` with `item_id` | The model no longer sees the item, also after a break. Deleting a call deletes its result. Useful for old pictures, which cost tokens in every answer |
| `conversation.item.retrieve` with `item_id` | Asks for one item |
| `response.create` | Asks for an answer: after a text message, or once every call has its result. Send in this order: the results, a frame taken after them, then this. A frame that came before a result can look to the model as if the action changed nothing. If the session is shown a screen and none has come since the last result, the answer waits for one, for a second at most. `frame_after: null`, which is ours, says that there is nothing to wait for. If the user typed or said something new since a call that has no result yet, the answer comes without that result. It can still be sent later. Under `response`, `instructions`, `tools`, `tool_choice`, `parallel_tool_calls` and `max_output_tokens` count for this answer only, and `metadata` comes back with it |
| `conversation.item.truncate` with `item_id` and `audio_end_ms` | You stopped playing this item there. The rest is taken out of the conversation, because nobody heard it |
| `output_audio_buffer.paused` with `item_id` and `audio_end_ms` | Ours, for sessions with `duplex`: [you hold what is playing](#talking-over-the-model), because someone speaks |
| `input_audio_buffer.clear` | Forgets the sound so far. If someone is speaking, the rest of what they say still counts |
| `response.cancel` | Stops the answer that is being written or was just asked for. Calls that you already have stay, and are in the `output` of its `response.done`: send a result for each, also if you didn't carry it out. If there is none, an `error` comes back with the code `response_cancel_not_active`, as at OpenAI |

| You receive | Meaning |
| --- | --- |
| `session.created`, `session.updated` | The session with all its settings. `unconfirmed_calls` are calls still waiting for a result after a break: send the results you have. `last_item_id` is the newest item of the conversation |
| `conversation.item.added` and `.done` | An item is saved: yours, what was said out loud, or the model's. `previous_item_id` is the one before it |
| `conversation.item.deleted`, `.retrieved` | The answers to those two requests |
| `input_audio_buffer.speech_started`, `speech_stopped`, `committed` | What the server heard. `item_id` is the item that it will be. Speaking stops an answer that is being written, unless `turn_detection.interrupt_response` is false |
| `conversation.item.input_audio_transcription.delta` | The next words, while someone is still speaking. With TinyASR they come a sentence at a time. Only from a server with [a speech model of its own](models.md#write-speech-down-while-it-is-spoken) |
| `conversation.item.input_audio_transcription.completed` | Everything that was said, in words. It comes before the answer, and most models get only these words. With a [speech model of its own](models.md#write-speech-down-while-it-is-spoken) the server has them at once, otherwise this takes about 0.3 s. A model that hears by itself gets the recording too, and types more names right with both; set `transcription` to null for sooner answers from its sound alone. If a recording can't be written down, `.failed` comes instead |
| `response.created` | An answer has begun |
| `response.output_text.delta` and `.done` | The answer, as it is written and complete |
| `response.output_audio.delta` and `.done`, `response.output_audio_transcript.delta` and `.done` | The same in a session with [speech out](#speech-out): the sound, and its words |
| `response.joined`, `conversation.item.truncated`, `output_audio_buffer.resume` | What came of [talking over the model](#talking-over-the-model) |
| `response.output_item.added`, then `response.function_call_arguments.delta` | The model has begun to write a call, and more of its arguments. Good for showing or preparing what comes, or for acting early, such as on each finished line of a script. At this point nothing is checked or saved. If the call is dropped, because it was wrong or the answer was stopped, `response.output_item.done` comes with the status `incomplete`, and the model never knows that it wrote it. The same goes for a call that was still being written when the connection broke. So if you acted on it, say so in a message |
| `response.content_part.added` and `.done`, `input_audio_buffer.cleared` | Sent as at OpenAI, and you can ignore them. Text also comes between a `response.output_item.added` and a `response.output_item.done` |
| `response.function_call_arguments.done` | A call to one of your tools, complete. Carry it out at once: the model may still be writing the next one. Send its result whenever you have it, and `response.create` after `response.done`. The call stands whatever happens to the rest of the answer. The arguments always fit its schema: a call that doesn't is asked for once more, and if that fails too, the answer fails. If good calls went out before it, the answer ends with those instead, and the model goes on once it has their results. A call that says the same as one before it in the answer comes at the end, because some models repeat themselves by mistake. `picture` says which frame the model saw: the first 16 characters of the SHA-256 of what you sent as `image` |
| `response.done` | The end of an answer, with everything in `output`, and its tokens in `usage`. `status` is `incomplete` when it hit `max_output_tokens`. An empty one means the model chose to keep watching. It looks again by itself when the screen changes, or after 5 seconds. If you never showed a frame, there is nothing to watch: the model had nothing to add, and no more follows. If your app sends its screen as picture messages, it looks again less and less often while none comes, down to once a minute. `screen_unchanged`, which is ours, is true if such a picture shows the same as the one before the model's last step, or if none came since. The model is not told: what to do about it is up to your app |
| `error` | Something was wrong with an event, or the model server has been away for 20 seconds. The session stays open, and an answer that waits for the model server comes once it is back |

The server closes with code 4001 when the session was opened on another connection, and the session is saved. After any other break, connect again with the session's id. Then send, in this order: the results you have for `unconfirmed_calls`, anything you said that was not confirmed, and the newest frame, because frames are not saved. Keep that frame up to date while you are disconnected. Sound isn't saved, only its words. So keep the sound of an item until its `input_audio_transcription.completed`; if `conversation.item.retrieve` shows no `transcript` after a break, delete the item and send the sound again.

With `alive=1` in the address, `session.alive` comes every second. If it stays away for 4 seconds, connect again. When a laptop changes its network, nothing else says so soon that the old connection is dead.

## Over WebRTC

The same session, for poor lines and quick changes. Our clients for [Python](python.md#over-webrtc) and [web pages](web.md#over-webrtc) do all of this for you. It works as at OpenAI:

1. Make a data channel, and add a track for sound and one for video if you have them.
2. Send your offer to `POST /v1/realtime/calls?model=NAME`, with `Content-Type: application/sdp` and the key as `Authorization: Bearer KEY`. `&session=ID` picks up a saved session, whichever way it was opened.
3. The answer comes back with status 201. All events then go over the data channel.

What is different from a WebSocket:

- Sound and video arrive on their tracks, so you don't send `input_audio_buffer.append`, and `format` is ignored. The model still looks at single pictures: the server takes the newest frame of the video.
- `input_image_buffer.video_started` says that the video has arrived. Until then, send pictures with `input_image_buffer.append` if the model must see something.
- After a call's result, the answer waits for a frame taken later, for 4 seconds at most. So send the result and `response.create`, and no picture.
- One event holds at most 256 KB, so make large pictures smaller.
- Name the data channel's protocol `openpersist`, and `session.alive` comes every second. If it stays away for 3 seconds, the connection is broken: open it again with the session's id. WebRTC itself takes 7 seconds or more to notice.
- `session.closed` with `code` and `reason` comes before the server closes, because a data channel can't say why. The codes are those above.
- Status 501 means that this server has no WebRTC. Use a WebSocket then.

## Speech out

Ask for it, and answers come as speech, whichever model writes them:

```json
{"type": "session.update", "session": {"type": "realtime", "output_modalities": ["audio"], "audio": {"output": {"voice": "F1", "speed": 1.0}}}}
```

- **The sound** comes in `response.output_audio.delta`, as base64 of 16-bit mono samples, 24,000 a second. It comes faster than it is spoken, so keep it and play it in order. The words come in `response.output_audio_transcript.delta`, as soon as the model has written them. There are no `response.output_text` events then.
- **Sentence by sentence.** The first one is spoken while the model writes the second. Calls don't wait for the voice.
- **The voices** are `F1` to `F5`, which are higher, and `M1` to `M5`, which are lower. The name of another voice, such as one of OpenAI's, is listed under `not_supported`, and you get `F1`. `speed` is 0.25 to 2.
- **When someone speaks,** the answer stops. Stop playing, drop what you still have, and send `conversation.item.truncate` with the milliseconds of the item that were heard. The model then only remembers that much. Our clients do this for you.
- **A server without a voice** answers in text and says so: `session.updated` shows `output_modalities` as `["text"]`. `openpersist up` [has one](models.md#say-the-answers-aloud).

Over WebRTC, the sound comes through the data channel too, and not on a track.

## Talking over the model

With `duplex`, which is ours, speaking doesn't stop the model. It works with any model, on an ordinary llama.cpp or vLLM:

```json
{"type": "session.update", "session": {"type": "realtime", "duplex": true}}
```

- **What is new joins the answer.** While the model writes, someone says "make it Wednesday". The model stops at the end of the sentence, reads those words and the newest screen, and writes on. It stays one answer: `response.joined` names it in `response_id`, says in `item_ids` what joined, and in `output_from` with which item of the `output` the new part begins. The part before it has the status `incomplete`.
- **Questions are answered while your functions run.** If someone speaks and a call has no result after half a second, the model is told that it is still running, and answers. Send the result as always once you have it. The model then hears of it.
- **The work goes on.** After it has answered something that was said between two steps, the model is asked once more by itself, and can go on with what it was doing.
- **A cough changes nothing.** Only words count. If a recording has none, its item is deleted.

With speech out, say what the user heard:

1. At `input_audio_buffer.speech_started`, hold what is playing and send `output_audio_buffer.paused` with the `item_id` and how many milliseconds of it were heard. If nothing was playing, send `item_id: null`.
2. If it was words, `conversation.item.truncated` comes for each item that was not heard to its end. Drop the rest of those. The model is told that the rest was not spoken.
3. Then, or if there were no words, `output_audio_buffer.resume` comes. Play on.

If the model wrote several calls at once, those that you have not begun when someone speaks should not be carried out. Say so in their results, and the model decides again. Our clients do.

## Notes to the model

While it watches or listens, the model reads a short note after what the user said:

| When | Note |
| --- | --- |
| It waits, and the screen changed | (You are already waiting, and this is the screen now. If what the user asked for can be done or answered now, do it at once, without explaining. Otherwise call keep_watching.) |
| It waits, and no picture came | (You have waited 5 seconds, and nothing has changed on the screen. Compare the screen with what the user asked for. If it is done, say so. If you are waiting for something to appear, call keep_watching.) |
| It looks for [things to report](python.md#once-for-each-time) | (This is the picture now. Call tell_what_is_so with what is so in it. If the user asked for something else that can be done or answered now, do that. Don't explain.) |
| [Someone is still speaking](#acting-while-someone-speaks) | (The user is still speaking, and more is coming. Act on what is already clear and not done yet. Otherwise call keep_watching.) |
| They have stopped | (The user has finished speaking, and what they said is complete now. Do what is left of it. If nothing is left, answer them.) |

To say this in your own words, turn them off and use `instructions`:

```json
{"type": "session.update", "session": {"type": "realtime", "notes": false}}
```

The model can still call `keep_watching`. Without the notes, Gemma 4 12B stayed silent when what it waited for appeared.

Other notes only say what happened, such as that a function is still running, and stay.

## Acting while someone speaks

There are two ways to listen, and your app picks one:

- **Wait for the pause.** The default, as at OpenAI: the model is asked once someone has stopped speaking.
- **Keep feeding.** The model is asked again and again while someone is still speaking, each time with everything they said so far. It can call your functions in the middle of a sentence.

Turn the second one on in `session.update`, with the milliseconds of new speech after which the model is asked again:

```json
{"type": "session.update", "session": {"type": "realtime", "audio": {"input": {"turn_detection": {"type": "server_vad", "early_response_ms": 300}}}}}
```

`early_response_ms` is 100 to 5000, and is ours, not OpenAI's. In the clients it is `early=0.3`. The rest of the connection stays the same:

- **Calls come as always,** but between `speech_started` and `speech_stopped`. Send the result, a new frame and `response.create` as always. The model then goes on with what it hears next.
- **Words wait.** While someone speaks, only calls go out. The answer in words comes after the pause, and the model then knows what it already did. A typed question is still answered at once.
- **You hear nothing of a look that found nothing to do.** One that is still running when the speech ends is dropped, so the answer after the pause is not later than without this mode.
- **What is said stays one item,** also if calls already followed from it. Its `conversation.item.added` comes early, with the status `in_progress`, and its `conversation.item.done` when it is complete.
- **The model can correct itself.** After "delete the draft, no, open it", it sees the whole sentence and its own call, and can call something else. It can't undo what your function did. So while someone speaks, hold back what can't be undone, or ask first.
- `input_audio_buffer.clear` drops what is being said. If nothing followed from it yet, `conversation.item.deleted` comes.

It needs functions, `tool_choice` `auto` and `create_response`. The model is asked one question at a time, so on a slow model the looks are further apart than you asked for.

**What it costs:** more requests. With 300 ms, a request of two seconds with four more words behind it took 8 answers and 8 transcripts instead of 2 and 1. The model server still knows the start of the prompt, so most of each is not read again, but a company that hosts the model may charge for it.

**How well it works depends on the model.** It has to know when half a sentence is enough. Of 24 spoken requests, Gemma 4 12B got [22 right](evals.md#check-speech) with a speech model of its own beside it, and 6 when it wrote the speech down itself. Waiting for the pause, it got all 24 right either way. The mistakes were calls that came too soon, such as a light in a room that nobody had named yet. So use [a speech model](models.md#write-speech-down-while-it-is-spoken) for this mode. It also helps to have `instructions` that say what must be certain first. With `transcription` null it goes by the sound alone, which is faster, but Gemma 4 12B then mostly failed on half sentences in a small test.

## Long sessions

The model sees a limited part of a long session. After 60 messages, calls and results, or once the model's limit comes near, the older half drops out of what it sees. The last ten things that the user typed or said stay, up to about 4,000 letters. Say in `instructions` what must always hold.

## Known gaps

- Movement between two answers goes unseen.
- Other people talking nearby count as speech.
- If the service crashes in the moment before a recording was written down, only the fact that something was said is kept.
- With `duplex`, a small model may say something again after an "mm-hm", or lose the end of what it was saying.
