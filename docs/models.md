# Models

Your app names a model when it connects. To use another one, change that name. Nothing else in your app changes. A server with only one model needs no name.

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

`openpersist up` picks the model that suits your computer. To choose it yourself:

```
openpersist up --model gemma-4-e4b
```

It is downloaded once, 4 to 8 GB, and runs in [llama.cpp](https://github.com/ggml-org/llama.cpp).

### Your own model file

Any model that llama.cpp can run and that takes pictures works, as a `.gguf` file with its `mmproj` file in the same folder:

```
openpersist up --model /models/my-model-Q4_K_M.gguf
```

Apps then name it `my-model-Q4_K_M`. The server asks llama.cpp whether the model hears. The model should also be able to call functions, or it can only talk.

## With vLLM, for several sessions at once

[vLLM](https://github.com/vllm-project/vllm) answers several sessions faster than llama.cpp. It needs an NVIDIA GPU with 16 GB and Docker with GPU support. This starts vLLM with Qwen3.5 9B and a server in front of it, from a copy of the repository:

```
git clone https://github.com/Kickass-Labs/openpersist
cd openpersist
docker compose up --wait
```

The first start downloads about 20 GB. To run another model, copy `.env.example` to `.env` and change four lines there: `MODEL_REPO`, `QUANTIZATION`, `MODEL` and `TOOL_PARSER`.

## A model server that already runs

Do you have vLLM or llama.cpp running, on this computer or on a rented GPU? Then start only the session server and point it there. That part needs no GPU.

```
pip install "openpersist[server] @ git+https://github.com/Kickass-Labs/openpersist"
export ENGINE=vllm                          # or llama.cpp
export ENGINE_URL=https://gpu.example.com   # without /v1
export ENGINE_KEY=its-key                   # if it asks for one
export MODEL=gemma-4-12b                    # the name that the model server knows it by
export HEARS=1                              # if the model takes sound
openpersist-server
```

The model server must be started so that it can call functions and reuse what it has read. For vLLM, with Gemma 4 12B:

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

Pictures, sound and words travel to that server, so use one you trust, and `https` unless it is on your own network.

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
| `engine` | `vllm`, `llama.cpp`, or `vllm-inkling` for Inkling 2 Mini, which only runs [the browser agent](browser.md) |
| `url` | The address of the model server, without `/v1` |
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

## What makes a model work well

- **It takes pictures and calls functions.** Without the first it can't watch, without the second it can't act.
- **It answers without thinking first.** The server turns thinking off, because a long thought costs seconds in a live session.
- **It starts to answer soon.** That matters more here than how fast it writes, because most answers are short.
- **It is good enough at your job.** Small models miss small buttons and lose track of long lists. Try yours before you count on it.

[Check the speed](evals.md#check-speed) of any model on your own server with one command.
