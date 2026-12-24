# Models

Your app names a model when it connects. To use another one, change that name. Nothing else in your app changes. Without a name, you get the server's first one.

```python
openpersist.connect("gemma-4-12b")
openpersist.connect("qwen3.5-9b")
```

`GET /v1/models` lists what a server offers, and what each model takes:

```
curl http://127.0.0.1:8080/v1/models
```

A session stays with the model it started on. To switch, start another session.

## Which one to take

| Model | Sees | Hears | Memory | Take it for |
| --- | --- | --- | --- | --- |
| `gemma-4-12b` | yes | yes | NVIDIA card with 16 GB, or a Mac with 24 GB | Almost everything. Start here |
| `gemma-4-e4b` | yes | yes | NVIDIA card with 8 GB, or a Mac with 16 GB | Smaller computers |
| `gemma-4-e2b` | yes | yes | Less than that | Trying it out |
| `qwen3.5-9b` | yes | no | NVIDIA card with 16 GB | Apps without sound, and [the browser agent](browser.md) |

All four call your functions. A model that doesn't hear needs a second one that writes down what is said, such as [Gemma as its ears](#give-a-model-ears).

## On your own computer

See what you can use:

```
openpersist models
```

It looks into Ollama, LM Studio, vLLM and llama.cpp, and says which of their models work with openpersist, which don't, and why:

```text
You can use:
  gemma4:e4b   Ollama            sees, hears, calls functions
  gemma-4-12b  8 GB to download  sees, hears, calls functions, suits this computer best

You can't use:
  llama3.2:latest  Ollama  can't take pictures
```

Then start one:

```
openpersist up --model gemma4:e4b
```

Without `--model`, `openpersist up` takes the best one that is here already. If there is none, it downloads the one that suits your computer, once, 4 to 8 GB, and runs it in [llama.cpp](https://github.com/ggml-org/llama.cpp).

Before a model from another program is used, `up` tries it: the model gets two pictures and has to call a function with what it sees. If that goes wrong, you are told what happened, instead of finding out in your app.

| Program | What to know |
| --- | --- |
| Ollama | Nothing to set up. openpersist asks it for enough room for a session, which Ollama itself doesn't give on most cards |
| LM Studio | Turn on its server, in the app or with `lms server start`. It takes no sound, so add [`--words`](#write-speech-down-while-it-is-spoken) if people speak |
| vLLM, llama.cpp | They have to be [started with the right options](#a-model-server-that-already-runs) |

Models that run in Ollama's cloud are left out, because your pictures would leave your computer.

### Your own model file

Any model that llama.cpp can run and that takes pictures works, as a `.gguf` file with its `mmproj` file in the same folder:

```
openpersist up --model /models/my-model-Q4_K_M.gguf
```

Apps then name it `my-model-Q4_K_M`. It is tried first, like a model from another program.

## A model server that already runs

Is your model on another computer, a rented GPU or at a company? Then only the session server runs here, and needs no GPU. Give it the address:

```
openpersist up --at https://gpu.example.com
```

It finds out what runs there, the model's name and whether it hears, and tries it. A rented GPU that sleeps when nobody uses it gets five minutes to wake up. If the server has several models, say which with `--model`. If it asks for a key, set `ENGINE_KEY` before. Any server with OpenAI's chat format can be tried this way.

Pictures, sound and words travel to that server, so use one you trust, and `https` unless it is on your own network. A key is only sent over `https`.

For many users at once, run `openpersist-server`, which takes [everything from settings](server.md#openpersist-server) and starts without trying the model:

```
export ENGINE=vllm                          # or llama.cpp, ollama, lm-studio, openai
export ENGINE_URL=https://gpu.example.com   # without /v1
export ENGINE_KEY=its-key                   # if it asks for one
export MODEL=gemma-4-12b                    # the name that the model server knows it by
export HEARS=1                              # if the model takes sound
openpersist-server
```

[vLLM](https://github.com/vllm-project/vllm) answers several sessions at once faster than the others. The model server must be started so that it can call functions and reuse what it has read. For vLLM, with Gemma 4 12B:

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
| `--enable-auto-tool-choice`, `--tool-call-parser` | Without them, the model can't call your functions. The parser depends on the model: `gemma4` for Gemma 4, `qwen3_xml` for Qwen3.5 |
| `--enable-prefix-caching` | Without it, the model reads the whole session again for each answer |
| `--limit-mm-per-prompt` | vLLM may refuse prompts with several pictures or recordings without it |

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
| `engine` | `vllm`, `llama.cpp`, `ollama`, `lm-studio`, `openai` for any other server with OpenAI's chat format, `vllm-inkling` for Inkling 2 Mini, which only runs [the browser agent](browser.md), or `sherpa-onnx` to [write speech down](#write-speech-down-while-it-is-spoken) |
| `url` | The address of the model server, without `/v1`. Not for `sherpa-onnx` |
| `key` | The name of the environment variable with its key |
| `hears` | Whether the model takes sound |
| `ears` | Another table in the file, whose model writes speech down for this one |
| `max_sessions` | Sessions at once on this model |
| `company` | Who else gets the pictures and words, if it isn't you. Apps see it under `sent_to` in `/v1/models` |
| `session_header` | A header that keeps a session on the same one of several model servers |

### Give a model ears

A model that doesn't take sound can still be spoken to. Name a model that hears under `ears`. It writes down what was said, and the first model gets the words:

```toml
["qwen3.5-9b"]
engine = "llama.cpp"
url = "http://127.0.0.1:9000"
ears = "gemma-4-12b"
```

### Write speech down while it is spoken

A small speech model can do that part for any other model. It runs inside the server, on the processor and not on the graphics card, and has the words nearly as soon as they are said. The model that answers then gets pictures and text only, whichever one it is.

On your own computer, install it with one more package and add one option. It downloads the speech model once, 100 MB:

```
uv tool install "openpersist[words] @ https://github.com/Kickass-Labs/openpersist/archive/main.zip"
openpersist up --words
```

On a server, unpack a streaming model for [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) and give its folder a table of its own:

```toml
[words]
engine = "sherpa-onnx"
folder = "/models/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8"
threads = 2                # processor threads for it; 2 if left out

["gemma-4-12b"]
engine = "llama.cpp"
url = "http://127.0.0.1:9000"
ears = "words"
```

Apps can't pick `words`. With `hears = true` as well, the model that answers gets the recording and the words.

These models are ready to unpack, in [sherpa-onnx's list](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models). All are from NVIDIA and know English only. Gemma is there to compare:

| Model | Wrong words | The rest of the words come after | Processor time for a second of speech | Wrong words after 2 s of a sentence |
| --- | --- | --- | --- | --- |
| FastConformer, 80 ms (`openpersist up --words`) | 3.4% | 0.02 s | 0.15 s | 8.5% |
| Nemotron Speech Streaming, 560 ms | 2.7% | at once | 0.20 s | 4.3% |
| Nemotron Speech Streaming, 160 ms | 3.2% | 0.08 s | 0.58 s | 7.2% |
| Gemma 4 12B, on an RTX 4080 | 4.4% | 0.30 s | none | 21.5% |

Medians of 60 LibriSpeech recordings, people reading aloud with little noise, on an i5-13600K with two threads (`evals/writing.py`). "Processor time" is how long those two threads were busy. The speech models were trained on LibriSpeech too, though not on these recordings, so count on more mistakes with other voices and in a noisy room. FastConformer writes no capitals and no punctuation. The step in the name is how much sound a model waits for: with 560 ms, most sentences had no words yet after the first second. Check the licences before you sell something with them: Nemotron's allows it, and for FastConformer NVIDIA [points to its general terms](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_en_fastconformer_hybrid_large_streaming_80ms).

## What makes a model work well

- **It takes pictures and calls functions.** Without the first it can't watch, without the second it can't act.
- **It answers without thinking first.** The server turns thinking off, because a long thought costs seconds in a live session.
- **It starts to answer soon.** That matters more here than how fast it writes, because most answers are short.
- **It is good enough at your job.** Small models miss small buttons and lose track of long lists. Try yours before you count on it.

[Check the speed](evals.md#check-speed) of any model on your own server with one command.
