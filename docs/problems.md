# Fix a problem

Look for what you see. Our own client says what is wrong in the last line of the error. OpenAI's package shows the number.

## Connecting

| What you see | What to do |
| --- | --- |
| `there is no server at ...`, or `no connection to ...` in a web page | Check the address. Start one on this computer with `openpersist up`, or set `OPENPERSIST_SERVER` to the address of another |
| `a working key is needed`, or `401` | The key is missing or wrong. Check that `OPENPERSIST_KEY` is set in this window |
| `a key must not be sent over an open connection` | Use an address that begins with `wss://`, or with `https://` for a model server |
| `this web page may not connect`, or `403` in a browser | [Name the page](web.md#keys) with `openpersist up --origin`, or in `ORIGINS` for `openpersist-server` |
| `unknown model`, or `404` | The server has no model with that name. The message lists those it has, and so does `GET /v1/models`. Without a name, you get the first of them |
| `this session belongs to the model ...`, or `409` | Pick a session up with the model it started on |
| `unknown session` | The id is wrong, or the session was saved on another server |
| `all sessions are in use`, `503` when connecting, or close code `1013` | Too many sessions are open. Close one, or try again later |
| `the session was opened on another connection`, or close code `4001` | The same session was opened somewhere else. Only the newest connection counts |

## Installing, and connecting an agent

| What you see | What to do |
| --- | --- |
| `uv` or `openpersist` is not found | Open a new window. If that doesn't help, run `uv tool update-shell` and open another |
| `Run this in ...'s folder` | `openpersist connect` changes the agent's code, so go to its folder first. The message says how to get it |
| `... has changed since we tested it` | The agent moved the place where its address is. Nothing was changed. [Connect it by hand](agents.md#any-other-agent), and please [tell us](https://github.com/Kickass-Labs/openpersist/issues) |
| `The server part is missing` | There is no ready-made speech detection for a Mac with an Intel chip or Windows on ARM. Use a server somewhere else |
| The agent says that the key is wrong | Start it in the window where `OPENPERSIST_KEY` is set, with the line that `connect` printed |

## In a session

| What you see | What to do |
| --- | --- |
| `output must be text of at most 20000 characters` | A function returned too much, and the model still waits for its result. Return less. Newer versions of our Python and web clients cut it off by themselves, and tell the model |
| `model server unreachable` | With `openpersist-server`, check `ENGINE_URL` and that the model server runs. The answer comes by itself once it is back |
| `the model is starting or away`, and then nothing for a while | Usually the model is starting, because nobody has used it for some time. This can take a few minutes, and the answer then comes by itself |
| `needs a type hint` | Give each argument of your function a type, such as `room: str` |
| The model talks, but never calls a function | Say in the docstring what the function is for, and in `instructions` when to use it. With your own vLLM, check its [tool flags](server.md#start-the-model-server) |
| Speech gets no answer | The model has to hear: `audio` is under `input_modalities` in `GET /v1/models`. A recording also needs [silence at its end](python.md#let-it-hear-you) |
| `takes no sound`, or `takes no audio` | Pick a model with `audio` under `input_modalities` in `GET /v1/models` |
| `the microphone gives no sound at all` | It is muted, or the system doesn't let your terminal hear. On a Mac, allow it under System Settings > Privacy & Security > Microphone |
| It sees your desktop, but no windows | On a Mac, allow your terminal under System Settings > Privacy & Security > Screen Recording, then quit and open the terminal |
| It repeats what was said, and doesn't answer | Set `instructions`: what its job is, and that it should answer, such as "You run the front desk. Answer in one short sentence." |
| An answer is empty | The model chose to keep watching. It looks again when the picture changes, or after 5 seconds. Or it had nothing to add after a call: say in `instructions` that it should always say what it did |
| It acts on an old screen | Send the result of a call first, then a fresh frame, then `response.create`. Our clients do that for you. For others, an answer waits up to a second for the frame, so send one at least that often |
| It forgets something from the beginning | [Long sessions](protocol.md#long-sessions) drop their older half. Put what must always hold in `instructions` |

## `openpersist up`

| What you see | What to do |
| --- | --- |
| `Answers will start later than they could` | Other programs use the graphics memory. Close them and start again, or take a smaller model |
| `... can't take pictures`, `can't call functions` | A live session needs both. `openpersist models` lists the models that have them |
| `... can't be used`, and what went wrong | The model was tried and failed. Small models often do. The message says how; take another one from `openpersist models` |
| `vLLM was started without ...` | Start it with [the whole command](server.md#start-the-model-server) |
| `... runs, but has no chat model yet` | Download one in that program. The message says how |
| `... is installed, but offers no model now` | Start that program, and run `openpersist models` again |
| `... did not take the key in ENGINE_KEY` | The key is wrong, or for another server |
| `No model server could be reached at ...` | Check the address after `--at`, and that the server lets this computer in |
| `Port 8080 is in use` | Perhaps another `openpersist up` runs in another window. Use or stop that one, or add `--port 8081` and set `OPENPERSIST_SERVER` to `ws://127.0.0.1:8081` |
| `No NVIDIA card found` | It also uses cards from AMD and Intel. Without any, answers take very long |
| `llama.cpp needs two small packages` | Install them with the line it prints. They are missing on a bare Linux, such as a new server. On Fedora they are `libgomp` and `vulkan-loader` |
| `... can't be used yet, because Vulkan doesn't find it` | Install `libvulkan1`. A driver for servers can lack its Vulkan part: on Ubuntu that is `libnvidia-gl-` and the number of your driver. A container needs `NVIDIA_DRIVER_CAPABILITIES=all`. To go on without the card, set `LLAMA_ARG_DEVICE=none` |
| `The model could not be started` | The lines below it say why. Most often there is too little memory: try `--model gemma-4-e2b` |
| `Macs with an Intel chip are too slow` | Use a server somewhere else |

## Still stuck?

[Open an issue](https://github.com/Kickass-Labs/openpersist/issues) with the last lines of the error, your system and the model's name. Leave out your key and anything private from the session.
