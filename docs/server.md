# Run a server

There are two ways to run openpersist yourself. Both keep everything on your own machines.

| | `openpersist up` | `openpersist-server` |
| --- | --- | --- |
| For | One person, on one computer | [A model server that you already have](models.md#a-model-server-that-already-runs), such as vLLM. For several people at once |
| Runs the model | Yes, or uses one that is [here already](models.md#on-your-own-computer) or [elsewhere](models.md#a-model-server-that-already-runs) | No, you point it at one |
| Settings | Options on the command line | Environment variables |

## `openpersist up`

| Option | Meaning |
| --- | --- |
| `--model NAME` | [One of these](models.md#which-one-to-take), another one that `openpersist models` lists, or the path of a `.gguf` file. Without it, [the one that suits your computer](models.md#on-your-own-computer) |
| `--at URL` | [A model that runs elsewhere](models.md#a-model-server-that-already-runs). `ENGINE_KEY` is its key. With a `wss://` address, [the openpersist there](#an-agent-that-stops-when-the-line-breaks) |
| `--voice NAME` | [What says answers aloud](models.md#say-the-answers-aloud): `pokka-mini`, `supertonic-3` or `none` |
| `--ears NAME` | [What writes speech down](models.md#write-speech-down-while-it-is-spoken): `nemotron-3.5` if left out, `fastconformer`, `tinyasr-en`, `-es`, `-fr` or `-de`, or `none` |
| `--ahead`, `--no-ahead` | [Reads each picture as it arrives](#answers-that-start-sooner), or not. Without either, it does on an NVIDIA card with 16 GB or more, if there is room |
| `--reflexes` | [Acts at once on a screen that the model has judged before](#reactions-without-the-model). An experiment |
| `--port 8080` | Where programs connect |
| `--folder PATH` | Where downloads and saved sessions go |
| `--llama-server PROGRAM` | Your own llama.cpp, instead of a download |
| `--origin URL` | A web page that may connect, such as `http://localhost:3000`. Can be given several times |

Without `--folder`, everything is here:

| | |
| --- | --- |
| Windows | `%LOCALAPPDATA%\openpersist` |
| Mac | `~/Library/Application Support/openpersist` |
| Linux | `~/.local/share/openpersist` |

`sessions.db` in it holds the saved sessions, `models` the models, `speech` the one that writes speech down, and `model.log` what llama.cpp says. Delete the folder and all of it is gone.

It listens only to programs on this computer.

## Your GPU is on another computer

At home or rented, SSH is the shortest way to it: no key, no certificate and no open port. Install openpersist there, start `openpersist up`, and keep this running where your program is:

```
ssh -N -L 8080:127.0.0.1:8080 you@gpu-computer
```

Your program then finds the server at the usual address, `ws://127.0.0.1:8080`, as if it ran on your own computer.

Is only the model there, in vLLM for example? Then bring its port here and run the rest on your own computer:

```
ssh -N -L 8000:127.0.0.1:8000 you@gpu-computer
openpersist up --at http://127.0.0.1:8000      # in a second window
```

### An agent that stops when the line breaks

Our own clients connect again by themselves. Most agents made for OpenAI stop for good. If openpersist runs on another computer, start this where the agent is:

```
export OPENPERSIST_KEY=...                       # if the server asks for one
openpersist up --at wss://live.example.com
```

The agent connects to `ws://127.0.0.1:8080`, as if the server ran here. When the line breaks, its connection stays, and the session goes on once the line is back, for up to a day. The last minute of what is said in the meantime is heard then. Through SSH, bring the port here as 8081, and use `--at ws://127.0.0.1:8081`.

## `openpersist-server`

For several people at once, or for a server that others use. It runs no model itself, so [start a model server](#start-the-model-server) first. Then give it the address:

```
export ENGINE=vllm                          # or llama.cpp, ollama, lm-studio, openai
export ENGINE_URL=https://gpu.example.com   # without /v1
export ENGINE_KEY=its-key                   # if it asks for one
export MODEL=gemma-4-12b                    # the name that the model server knows it by
export HEARS=1                              # if the model takes sound
openpersist-server
```

These are its settings:

| Variable | Meaning | If left out |
| --- | --- | --- |
| `ENGINE` | `vllm`, `llama.cpp`, `ollama`, `lm-studio`, `openai` or `vllm-inkling` | `vllm` |
| `ENGINE_URL` | The address of the model server, without `/v1` | needed |
| `ENGINE_KEY` | Its key | none |
| `ENGINE_SESSION_HEADER` | A header that keeps a session on the same one of several model servers | none |
| `ENGINE_SLEEPS` | `1` if its GPU stops while nobody uses it. Each new connection then wakes it | no |
| `ENGINE_AHEAD` | `1` [reads each picture as it arrives](#answers-that-start-sooner) | no |
| `ENGINE_REFLEXES` | `1` [acts at once on a screen that the model has judged before](#reactions-without-the-model) | no |
| `MODEL` | The model's name, for the model server and for apps | needed |
| `HEARS` | `1` if the model takes sound | no |
| `MODELS` | A file with [several models](#several-models-on-one-server), or the text of one where you can't have a file. In place of all of the above | none |
| `MAX_SESSIONS` | Sessions at once, on all models together | `4` |
| `ORIGINS` | Web pages that may connect, with spaces between them | none |
| `SESSIONS_FILE` | Where sessions are saved | `sessions.db` |
| `ICE_SERVERS` | For [WebRTC](#webrtc): STUN and TURN servers, as JSON in the form that browsers take | none |
| `SERVER_KEY` | [A key](#put-it-on-the-internet) that everyone needs, at least 16 characters. `openpersist up` takes it too | none, and everyone may connect |
| `HOST`, `PORT` | Where it listens | `127.0.0.1`, `8080` |
| `MAX_FRAMES`, `KEEP_FRAMES` | Pictures in one prompt before older ones are dropped, and how many then stay. No more than the model server takes, which is `--limit-mm-per-prompt` in vLLM. Before a page sent as a message goes, the model writes down the facts on it | `6`, `2` |

## Start the model server

[vLLM](https://github.com/vllm-project/vllm) answers several sessions at once faster than the others. It must be started so that it can call functions and reuse what it has read. For vLLM, with Gemma 4 12B:

```
vllm serve google/gemma-4-12B-it-qat-w4a16-ct \
  --served-model-name=gemma-4-12b \
  --enable-auto-tool-choice --tool-call-parser=gemma4 \
  --chat-template=examples/tool_chat_template_gemma4.jinja \
  --enable-prefix-caching \
  --max-model-len=12288 \
  --limit-mm-per-prompt='{"image":6,"audio":6}'
```

| Flag | Why |
| --- | --- |
| `--enable-auto-tool-choice`, `--tool-call-parser` | Without them, the model can't call your functions. The parser depends on the model, see below |
| `--enable-prefix-caching` | Without it, the model reads the whole session again for each answer |
| `--limit-mm-per-prompt` | vLLM may refuse prompts with several pictures or recordings without it |

The parsers depend on the model. If they are missing for one of these, `openpersist up --at` says so:

| Model | Flags | Tried by us |
| --- | --- | --- |
| Gemma 4 | `--tool-call-parser=gemma4`, and the chat template above | yes |
| Qwen4 | `--tool-call-parser=qwen4 --reasoning-parser=qwen4`, vLLM 0.36 or newer, `thoughts = 60` [in the list of models](#several-models-on-one-server), and `--trust-remote-code`, which runs a program of Qwen's from Hugging Face | yes |
| Agent-Venus 35B | As Qwen4, on which it is built: `--tool-call-parser=qwen4 --reasoning-parser=qwen4` and `--trust-remote-code` | yes |
| Agent-Venus 125B | `--tool-call-parser=qwen3_coder --reasoning-parser=qwen3` | |
| Qwen3.8 | `--tool-call-parser=qwen3_coder` | yes, 27B and Flash Next |
| Qwen3.5 | `--tool-call-parser=qwen3_xml` | yes |
| UI-Venus 2 | `--tool-call-parser=qwen3_xml --reasoning-parser=qwen3` | in llama.cpp. [It repeats its calls](models.md#models-that-dont-work) |
| Inkling 2 | `--tool-call-parser=inkling`, and no `--reasoning-parser`: openpersist itself says when it may think | yes |
| Muse Glimmer | `--tool-call-parser=muse_glimmer --reasoning-parser=muse_glimmer`. vLLM 0.36.0 only loads the full version, 60 GB | yes |
| Nemotron 3 and 3.5 | `--tool-call-parser=qwen3_coder --reasoning-parser=nemotron_v3`, vLLM 0.36 or newer, and `--trust-remote-code`, which runs programs of NVIDIA's from Hugging Face | yes, 3.5 Super |
| DeepSeek V4.1 | `--tool-call-parser=deepseek_v41 --reasoning-parser=deepseek_v41`, and `--tokenizer-mode=deepseek_v41`. On two GPUs also `--engram-config='{"cpu_offload":true}'`, with 256 GB of memory in the computer | yes, Flash |
| Kimi K3 and K3.1 | `--tool-call-parser=kimi_k3 --reasoning-parser=kimi_k3`, and `--trust-remote-code`, which runs programs of Moonshot's from Hugging Face | yes, K3.1 Pro, briefly |
| GLM-5 | `--tool-call-parser=glm47 --reasoning-parser=glm47`, and `VLLM_USE_RUST_FRONTEND=1` in front of the command: without it, vLLM 0.36.0 takes no pictures for GLM | yes, 5.3 Flash |
| GLM-4.6V | `--tool-call-parser=glm45 --reasoning-parser=glm45` | |
| Hy4 | `--tool-call-parser=hy_v4 --reasoning-parser=hy_v4`. 4.1 flash needs Tencent's own image, `vllm/vllm-openai:hy41-flash` | yes, 4.1 flash |
| MiniMax M3 | `--tool-call-parser=minimax_m3 --reasoning-parser=minimax_m3` | |
| Ministral 3 | `--tool-call-parser=mistral` | in llama.cpp |
| NemoChonk | `--tool-call-parser=mistral --reasoning-parser=mistral --tokenizer-mode=mistral`, `--config-format=mistral --load-format=mistral`, and [Mistral's own vLLM](https://github.com/mistral/Mistral5-NemoChonk-Preview), which takes the weights from a folder only | yes, Nano |
| Holotron4 | As Nemotron 3, on which it is built: `--tool-call-parser=qwen3_coder --reasoning-parser=nemotron_v3` and `--trust-remote-code` | yes |
| Holo4 | `--tool-call-parser=qwen3_coder --reasoning-parser=qwen3`, and `--limit-mm-per-prompt='{"image":6,"video":0}'` | yes |
| Ling 3 | `--tool-call-parser=ling3 --reasoning-parser=ling3`, and `--trust-remote-code`, which runs programs of Ant's from Hugging Face. 3.3 flash needs a vLLM newer than 0.36.0, such as the image `vllm/vllm-openai:nightly` | yes, 3.2 Air and 3.3 flash |
| LFM3 | `--tool-call-parser=qwen3_coder --reasoning-parser=qwen3` | |
| Qwen3-VL | `--tool-call-parser=hermes` | |
| MiniCPM-V | `--tool-call-parser=qwen3_coder --reasoning-parser=qwen3`, and `--limit-mm-per-prompt='{"image":6,"video":0}'`. Without the last one, vLLM keeps memory free for video, and 4.7 35B didn't start on 48 GB | yes, 4.7 35B |
| Step 3.7 | `--tool-call-parser=step3p5 --reasoning-parser=step3p5`, and `--trust-remote-code`, which runs programs of StepFun's from Hugging Face. The 4-bit version also needs `--quantization=modelopt --kv-cache-dtype=fp8` | yes, Flash |
| Step3-VL | `--tool-call-parser=hermes --reasoning-parser=deepseek_r1` | |

Those that we haven't tried are from vLLM's documentation and the models' own pages. For others, look [in vLLM's list](https://docs.vllm.ai/en/latest/features/tool_calling/).

The chat template is a file from vLLM's own repository. For sound, vLLM also needs `pip install av scipy soundfile soxr`.

llama.cpp needs `--jinja`, the model's `mmproj` file with `--mmproj`, and room for a session with `--ctx-size 14336`.

## Several models on one server

List them in a file, with a table for each. Apps pick one by its name.

```toml
["gemma-4-12b"]
engine = "vllm"
url = "https://gpu.example.com"
key = "GEMMA_KEY"          # the environment variable that has its key, and not the key
hears = true
max_sessions = 4

["qwen3.5-9b"]
engine = "llama.cpp"
url = "http://127.0.0.1:9000"
```

```
MODELS=models.toml openpersist-server
```

| Setting | Meaning |
| --- | --- |
| `engine` | `vllm`, `llama.cpp`, `ollama`, `lm-studio`, `openai` for any other server with OpenAI's chat format, `vllm-inkling` for Inkling 2 Mini, or `sherpa-onnx` to [write speech down](#write-speech-down) |
| `url` | The address of the model server, without `/v1`. Not for `sherpa-onnx` |
| `key` | The name of the environment variable with its key |
| `hears` | Whether the model takes sound |
| `voice` | Another table in the file, of [what says the answers aloud](#give-a-model-a-voice) |
| `ears` | Another table in the file, whose model writes speech down for this one |
| `max_sessions` | Sessions at once on this model |
| `company` | Who else gets the pictures and words, if it isn't you. Apps see it under `sent_to` in `/v1/models` |
| `session_header` | A header that keeps a session on the same one of several model servers |
| `ahead` | `true` [reads each picture as it arrives](#answers-that-start-sooner) |
| `reflexes` | `true` [acts at once on a screen that the model has judged before](#reactions-without-the-model) |
| `sleeps` | `true` if its GPU stops while nobody uses it. Each new connection then wakes it |
| `thoughts` | Tokens that the model may think before it answers, on top of the answer. Set it to 60 for Qwen4, which otherwise sometimes says that it did something and didn't. A model that always thinks gets room for it by itself |

### Give a model ears

A model that doesn't take sound can still be spoken to. Name a model that hears under `ears`. It writes down what was said, and the first model gets the words:

```toml
["qwen3.5-9b"]
engine = "llama.cpp"
url = "http://127.0.0.1:9000"
ears = "gemma-4-12b"
```

### Write speech down

Every model can get speech [as text, while it is spoken](models.md#write-speech-down-while-it-is-spoken). Unpack a streaming model for [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) and give its folder a table of its own:

```toml
[speech]
engine = "sherpa-onnx"
folder = "/models/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11"
threads = 1                # processor threads for one piece of sound; 1 if left out
at_once = 8                # pieces of sound at the same time; one for each processor if left out, and at most 8

["gemma-4-12b"]
engine = "llama.cpp"
url = "http://127.0.0.1:9000"
ears = "speech"
```

For [TinyASR](https://github.com/dkaraush/tinyasr), install `openpersist[tinyasr]`. Its folder needs three files from there, under the same names: `web/tinyasr-relaxed.wasm`, `models/silero_vad.onnx.gz` and one of the `models/*.tzf.gz`.

```toml
[speech]
engine = "tinyasr"
folder = "/models/tinyasr"
language = "de"            # what is spoken if the app doesn't say; the model's first language if left out
```

Apps can't pick `speech`. With `hears = true` as well, the model that answers gets the recording and the words.

### Give a model a voice

For [speech out](protocol.md#speech-out), download the folder `pokka-mini-q8` of [Pokka](https://huggingface.co/bgub/pokka/tree/main/pokka-mini-q8) and name its table under `voice`:

```toml
[aloud]
engine = "pokka"
folder = "/models/pokka-mini-q8"
at_once = 4                # sentences at the same time; half the processors if left out, and at most 4

["gemma-4-12b"]
engine = "llama.cpp"
url = "http://127.0.0.1:9000"
voice = "aloud"
```

For [Supertonic 3](https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11), the engine is `sherpa-onnx-voice`. It also takes `threads`, the processor threads for one sentence: 2 if left out.

## Addresses

| | |
| --- | --- |
| `ws://.../v1/realtime?model=NAME` | [The live connection](protocol.md) |
| `POST /v1/realtime/calls?model=NAME` | The same [over WebRTC](protocol.md#over-webrtc) |
| `GET /v1/models` | The models, and what each takes |
| `POST /v1/realtime/client_secrets?seconds=60` | [A short-lived key for a web page](web.md#keys), if the server has a `SERVER_KEY` |
| `GET /health` | `ok` while the server runs |

## Answers that start sooner

The model can read each new picture as it arrives, so that an answer only waits for your words. `openpersist up` does this by itself with its own model on an NVIDIA card with 16 GB or more, if there is room. `--ahead` turns it on elsewhere, and `--no-ahead` turns it off. The model then also begins its answer in the pause after speech, before it is sure that you are done. If you go on, that answer is dropped. Works with llama.cpp and vLLM. For `openpersist-server`, set `ENGINE_AHEAD=1`, or `ahead = true` for a model in `MODELS`.

Median time until the answer begins:

| | Without | Reading ahead |
| --- | --- | --- |
| RTX 4080, `gemma-4-12b`, the picture has been there for a second or two | 0.21 s | 0.12 s |
| The same, with a new picture every second | 0.15 s | 0.05 s |
| MacBook, M2 Pro, 16 GB, `gemma-4-e4b`, the picture has been there for a second or two | 1.08 s | 0.21 s |
| The same, with a new picture every second | 0.94 s | 0.22 s |

It also reads pictures that no answer needs. With one every second, that kept the RTX 4080 busy for 19% of the time, and the MacBook for 86%. On a computer that is short of memory, it takes about 2 GB more than `openpersist up` otherwise does. A picture that arrives together with the question gains nothing.

## Reactions without the model

An experiment, and off unless you turn it on: `openpersist up --reflexes`, `ENGINE_REFLEXES=1`, or `reflexes = true` for a model in `MODELS`.

It is for functions marked with [`once`](python.md#let-it-speak-up-by-itself). The session remembers what the model said about each screen. When the same screen comes back, your function is called without asking the model again. A screen that is new still goes to the model.

- **The first time takes as long as ever.** So does a camera, whose pictures are never quite the same.
- **Mistakes are remembered too.** If the model misjudges a screen, the same mistake comes back with it, only faster.
- **The rest of the screen may change.** From about the third time, the session knows what the screens had in common when something was so. If all of that is there again, your function is called at once, even with another time on the clock or more rows in a table, and the model checks that screen afterwards. If it disagrees, the session won't act on the same grounds again. The call has been made by then, so don't use this for something that can't be taken back.
- **It is forgotten** when you change the instructions or the functions, when someone says something, and when the session ends or reconnects.

On an RTX 4080 with `gemma-4-12b`, on screens drawn for the test, a call came 0.36 to 0.55 s after the screen changed, and less than 0.02 s after it when that screen came back. The model was asked 22 to 84% less, but as often as before with a clock on the screen. `evals/again.py` measures it.

Real apps gain less. The same on recordings of 1.5 to 2 minutes, median time until the call:

| | Without | With | Calls in less than 0.02 s | Model asked |
| --- | --- | --- | --- | --- |
| A dialog in JupyterLab | 0.36 s | 0.02 s | 6 of 11 | 41% less |
| An error in a notebook | 0.36 s | 0.53 s | 0 of 8 | 30% less |
| A load test in Locust | 0.55 s | 0.39 s | 3 of 12 | 2% less |

The model made as many mistakes with it as without. The error came later because this card takes about 0.15 s longer for a look after 2 seconds without work, and it rests more when it is asked less.

## WebRTC

Install openpersist with it, which adds about 130 MB. `openpersist up` and `openpersist-server` then both offer it:

```
uv tool install "openpersist[webrtc]"
```

All sessions share one UDP port, with the same number as the server's own: 8080, unless you chose another. The port opens with the first such session, on all of the computer's addresses, but only clients that opened a session get through.

- **On your own computer:** nothing to set up.
- **On a server elsewhere:** let UDP port 8080 in. With Docker, add `-p 8080:8080/udp`.
- **Where no UDP gets in**, as at Railway or Render: run `openpersist-server` and name a TURN server, which passes everything on. Clients need no setting for it. With `ICE_SERVERS`, sessions don't use the shared port.

  ```
  ICE_SERVERS=[{"urls": ["turns:turn.example.com:443?transport=tcp"], "username": "...", "credential": "..."}]
  ```

Unpacking the video takes about 9% of a processor core for each session, against 2% for a session with pictures.

The server tells clients to come to the name that they used for it. So that name has to lead straight to the server, and a proxy in front has to keep the `Host` header, as Caddy does. Otherwise clients go on over a WebSocket.

## Put it on the internet

For an app whose users are elsewhere, on AWS for example. It takes one key, and [Caddy](https://caddyserver.com/docs/install) for `https`.

1. Make a key, and start the server with it. `openpersist up` and `openpersist-server` both take it:

   ```
   export SERVER_KEY=$(openssl rand -hex 32)
   echo $SERVER_KEY
   openpersist up
   ```

2. Point your domain at the computer, let ports 80 and 443 in, and run this beside it. Caddy gets the certificate by itself:

   ```
   sudo caddy reverse-proxy --from live.example.com --to 127.0.0.1:8080
   ```

3. Where your program runs, set the address and the same key:

   ```
   export OPENPERSIST_SERVER=wss://live.example.com
   export OPENPERSIST_KEY=the-key
   ```

Keep the key on your own servers. A web page gets [a short-lived one](web.md#keys) from your backend instead.

It is one key for all: whoever has it can use every model and open every session whose id they know. To change it, start the server with another one. Sessions that were cut off can be opened again with the new key.

## Keep it private

**Without `SERVER_KEY`, anyone who can reach the server can use it.** So leave it on `127.0.0.1`, [use SSH](#your-gpu-is-on-another-computer), or put it in a private network such as Tailscale or WireGuard.

Web pages are refused unless they bring a short-lived key, or you name them in `ORIGINS` or with `--origin`. Otherwise any site you visit could use your model.
