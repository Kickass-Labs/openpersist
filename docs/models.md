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

| Model | Hears | Memory | Take it for |
| --- | --- | --- | --- |
| `gemma-4-12b` | yes | NVIDIA card with 16 GB, or a Mac with 24 GB | Almost everything. Start here |
| `gemma-4-e4b` | yes | NVIDIA card with 8 GB, or a Mac with 16 GB | Smaller computers |
| `gemma-4-e2b` | yes | Less than that | Trying it out |
| `nemotron-3.5-bolt-e4b` | no | The same as `gemma-4-e4b` | An alternative to it, from NVIDIA |
| `sico-gui-4b` | no | NVIDIA card with 8 GB | Using a computer. The best small one at hitting buttons, from Microsoft |
| `gemma-4-26b` | no | NVIDIA card with 24 GB, or with 16 GB and 32 GB in the computer | More careful than the others, and slower |
| `qwen4-35b-a3b` | no | The same, and 33 GB on the disk | The newest Qwen |
| `qwen3.8-27b` | no | NVIDIA card with 24 GB | Using a computer |
| `ministral-3-8b` | no | NVIDIA card with 8 GB | Quick calls, but not while someone is still speaking |
| `inkling-2-mini` | no | NVIDIA card with 16 GB | Thinks a moment before it acts |
| `qwen3.5-9b` | no | NVIDIA card with 16 GB | Using a computer |

On an NVIDIA card, `gemma-4-12b` takes 10.4 GB. With less than 11 GB free when it starts, `openpersist up` says so and takes a slower way that needs 9 GB. With 11.5 GB free, it also loads a small model that makes clicks and texts faster.

All of them see and call your functions. A model that doesn't hear needs a second one that writes down what is said, and `openpersist up` [brings one](#write-speech-down-while-it-is-spoken).

## On your own computer

See what you can use:

```
openpersist models
```

It looks into Ollama, LM Studio, vLLM and llama.cpp, and says which of their models work with openpersist, which don't, and why:

```text
You can use:
  gemma4:e4b   Ollama            sees, hears, calls functions
  gemma-4-12b  8 GB to download  sees, hears, calls functions

You can't use:
  llama3.2:latest  Ollama  can't take pictures
```

Then start one:

```
openpersist up --model gemma4:e4b
```

Without `--model`, `openpersist up` takes the one from the table that suits your computer, if you downloaded it before. If not, it takes the best one that Ollama, LM Studio or llama.cpp has here. If there is none, it downloads its own, once, 5 to 9 GB with the one that writes down speech, and runs it in [llama.cpp](https://github.com/ggml-org/llama.cpp). A model in vLLM is only taken if you name it.

Before a model from another program is used, `up` tries it: the model gets two pictures and has to call a function with what it sees. If that goes wrong, you are told what happened, instead of finding out in your app.

| Program | What to know |
| --- | --- |
| Ollama | Nothing to set up. openpersist asks it for enough room for a session, which Ollama itself doesn't give on most cards |
| LM Studio | Turn on its server, in the app or with `lms server start`. It takes no sound, so speech reaches it [as text](#write-speech-down-while-it-is-spoken) if people speak |
| vLLM, llama.cpp | They have to be [started with the right options](server.md#start-the-model-server) |

Models that run in Ollama's cloud are left out, because your pictures would leave your computer.

### Your own model file

Any model that llama.cpp can run and that takes pictures works, as a `.gguf` file with its `mmproj` file in the same folder:

```
openpersist up --model /models/my-model-Q4_K_M.gguf
```

Apps then name it `my-model-Q4_K_M`. It is tried first, like a model from another program.

## On a rented GPU

Each of these fits on one GPU, and ran in vLLM with openpersist. [How fast and how reliable they were](benchmarks.md#models).

| Model | GPU memory | Take it for |
| --- | --- | --- |
| Holo4 35B A3B | 48 GB | Using a computer. Start here for that |
| Qwen4 35B A3B | 48 GB | Speech and screens together |
| Nemotron 3.5 Super | 96 GB | Many sessions at once |
| Gemma 4 31B | 48 GB | The larger Gemma, for 3 sessions at most |
| Qwen3.8 27B | 48 GB | Using a computer, but slower to start than Holo4 |
| Inkling 2 Mini | 48 GB | Thinks a moment before it acts |
| MiniCPM-V 4.7 35B A3B | 48 GB | Speech and simple screens. It often misses buttons |
| Holotron4 30B | 48 GB | Clicking, with 27 sessions at once. It can [get stuck waiting](benchmarks.md#models), so prefer Holo4 |
| NemoChonk Nano 95B | 80 GB, H100 or newer | Speech, with 109 sessions at once. It always thinks first, so a call begins after 1.1 s. Its licence forbids hosting it for others |
| Ling 3.2 Air | 96 GB | Speech. Not for clicks: it presses too high |
| Muse Glimmer 1.5 | 96 GB | Speech and simple screens. It always thinks first, so a call begins after 2.8 s |
| Agent-Venus 35B | 96 GB | Speech and simple screens. It [mixes two scales](#where-a-model-clicks) when it clicks |
| Step 3.7 Flash, 4-bit | 288 GB, one B300 | Speech, with 99 sessions at once. It always thinks first, but a call begins after 0.5 s. It often presses too high or too low |
| Qwen3.8 Flash Next, 4-bit | 288 GB, one B300 | Speech and using a computer. The quickest of these. Its licence asks for a separate one if your business is hosting models, or an assistant for coding or office work |

These are larger. We ran each on two B300, 576 GB together:

| Model | Download | Take it for |
| --- | --- | --- |
| GLM-5.3-Flash | 328 GB | Using a computer, [in pixels](#where-a-model-clicks) |
| Hy4.1 flash, 4-bit | 215 GB | Speech and screens |
| Ling 3.3 flash, 4-bit | 342 GB | Speech and using a computer, [in pixels](#where-a-model-clicks) |
| DeepSeek V4.1 Flash | 510 GB | Speech and screens, [in pixels](#where-a-model-clicks) |

Kimi K3.1 Pro is a 1,561 GB download and ran on eight B300, 2,304 GB together. It took 26 minutes to load. We tried it with a few buttons and requests only, not with moving buttons.

If your app has a function for scrolling, say in its description which way a positive number goes. Holo4 took a negative one for down each time.

If you try Holo-3.1, end each request with "Use your function." Without it, the 4B called one in 1 of 10 requests, and with it in 10 of 10.

With Holo4, Holotron4, MiniCPM-V, Ling, Agent-Venus, Qwen3.8 Flash Next, GLM-5.3-Flash, Hy4.1 flash and DeepSeek V4.1 Flash, leave [`early`](protocol.md#acting-while-someone-speaks) off. They guess what someone is about to say.

[How to start them](server.md#start-the-model-server).

### Where a model clicks

Most models give a place as 0 to 1000, from left to right and from top to bottom, whatever the picture's size. Eight give pixels of the picture you sent, some or all of the time, even when they are asked for 0 to 1000:

| Model | |
| --- | --- |
| GLM-5.3-Flash, Ling 3.3 flash | Pixels, each time. Read that way, each hit 36 of 36 moving buttons |
| DeepSeek V4.1 Flash | 0 to 1000 for the first press in a session, and pixels from then on: 33 of 33 |
| NemoChonk Nano 95B | 0 to 1000, but the height in pixels in 7 of 36 presses |
| MiMo V2.6 Distill 9B | Pixels: 25 of 36, and none on our scale |
| Agent-Venus 35B | Now one, now the other: of 36 presses, 25 fit pixels and 9 fit 0 to 1000 |
| Qwen4 35B, Inkling 2 Small | Mostly 0 to 1000, with pixels now and then. Asked for pixels, they gave pixels |

openpersist asks GLM, Ling, DeepSeek, Qwen4 35B and Inkling 2 Small for pixels by itself, by their names, when your function is marked with [`openpersist.aims`](python.md#click-where-the-model-says). Without it, ask for pixels in your function's description, and say how large your pictures are. Don't ask Gemma 4 or Qwen3.5 4B for pixels: they still answer from 0 to 1000, and hit none of 20 buttons. We have not measured yet whether DeepSeek then keeps to pixels from the first press. For NemoChonk and Agent-Venus we know no way yet, and MiMo [has other problems](#models-that-dont-work).

## A model server that already runs

Does your model already run in vLLM or another model server, on a rented GPU or at a company? Then only openpersist runs here, and needs no GPU. Give it the address:

```
openpersist up --at https://gpu.example.com
```

It finds out what runs there, the model's name and whether it hears, and tries it. A rented GPU that sleeps when nobody uses it gets five minutes to wake up. If the server has several models, say which with `--model`. If it asks for a key, set `ENGINE_KEY` before. Any server with OpenAI's chat format can be tried this way.

### Services that host open models

OpenRouter, Together, Fireworks, DeepInfra and Hugging Face run models that are too large for your own card, and you pay for what you use. Put the service's key in `ENGINE_KEY`, and name a model that takes pictures:

```
openpersist up --at https://openrouter.ai/api/v1 --model deepseek/deepseek-v4.1-flash
```

| Service | Address |
| --- | --- |
| OpenRouter | `https://openrouter.ai/api/v1` |
| Together | `https://api.together.ai/v1` |
| Fireworks | `https://api.fireworks.ai/inference/v1` |
| DeepInfra | `https://api.deepinfra.com/v1/openai` |
| Hugging Face | `https://router.huggingface.co/v1` |

This follows the services' own documentation. We have not run a session on them yet. Expect later answers than from a GPU of your own, because each request sends its pictures again.

Pictures, sound and words travel to that server, so use one you trust, and `https` unless it is on your own network. A key is only sent over `https`.

For many users at once, [run `openpersist-server`](server.md#openpersist-server).

## Models that think first

A thought costs seconds in a live session, so openpersist asks every model to answer without one. Models differ in how they want to be asked. If one thinks anyway, or its server refuses the question, openpersist asks in the next way and stays with the one that works. You don't have to set anything. If your agent should have the thought, ask for it with [`reasoning`](protocol.md#every-event).

| Model | |
| --- | --- |
| Gemma 4, Qwen3.5 to 3.8, Nemotron 3, DeepSeek V4.1, Kimi K3.1 Pro, GLM-4.6V, Ling, Holo4, Holotron4, Agent-Venus 35B, MiniCPM-V 4.7 | Don't think when asked not to |
| MiniMax M3, Hy4 | The same, with a word of their own |
| Ministral 3 | Only thinks when asked to |
| Muse Glimmer, GLM-5.3-Flash, NemoChonk, Step 3.7, Step3-VL | Always think. They are asked for as little as they allow, and get room for it. Expect a slower answer |
| LFM3 | The 2B thinks although it is asked not to. Its first few answers may show that |
| Inkling 2, Qwen4 | Think for a moment, on purpose: they act more reliably that way. In llama.cpp, Inkling 2 often thinks of the request again after a function's result, and repeats the call |

This is mostly from the models' chat templates, which we ran with a session's messages in December 2026. On vLLM, a model that thinks needs [its `--reasoning-parser`](server.md#start-the-model-server). Otherwise its thoughts arrive as if they were the answer, and `openpersist up --at` refuses it.

## Models that don't work

Fara1.5 4B calls functions, but repeats a call after it was told the result. UI-Venus 2 9B does so too: it hits every button, then often presses it again instead of saying that it is done. SenseNova Loop 9B needs a newer llama.cpp than the one that `openpersist up` downloads. Sico-GUI 2B answers in words instead of a call; its 4B and 9B versions work. MiMo V2.6 Distill 9B often says that it is done without having called anything. Granite Vision 5.0 4B answers with its own instructions instead of a call. Molmo 3 takes no functions, and MolmoWeb 2 only knows its own fixed ones, as their chat templates and pages say.

Qwen2.5-VL, InternVL3.5 and SmolVLM2 come with a chat template that leaves out functions without a word, so they can't call any. `openpersist up` notices this when it tries them.

## Write speech down while it is spoken

Every model gets speech as text. A small speech model writes it down while someone is still speaking, inside the server, on the processor and not on the graphics card. The model that answers gets pictures and text, whichever one it is.

`openpersist up` does this by itself, with NVIDIA's Nemotron 3.5 ASR. It finds out which language is spoken, out of 28: Arabic, Bulgarian, Chinese, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Hindi, Hungarian, Italian, Japanese, Korean, Norwegian, Polish, Portuguese, Romanian, Russian, Slovak, Spanish, Swedish, Turkish, Ukrainian and Vietnamese. If your app knows the language, say so [when it connects](protocol.md), as in `"transcription": {"language": "de"}`. It made little difference in the four languages we tried.

| Option | |
| --- | --- |
| `openpersist up` | Nemotron 3.5 ASR, 680 MB |
| `openpersist up --ears fastconformer` | A lighter one for slow computers, 140 MB. English only, without capitals and punctuation |
| `openpersist up --ears tinyasr-en` | The smallest, 36 MB, for one language. Also `tinyasr-es`, `tinyasr-fr` and `tinyasr-de` |
| `openpersist up --ears none` | The model hears by itself, if it can |

TinyASR is Telegram's, and needs `uv tool install "openpersist[tinyasr]"`. It takes a third of the memory of Nemotron, and got fewer words wrong in French and German. Its words are there as soon for a request of two seconds, but later after long sentences: [the numbers](evals.md#tinyasr). The language in its name is the one that it expects. If your app names another, the English one also knows `ru` and `uk`, the Spanish one `en`, `it` and `pt`, and the French and German ones each other's.

On a server of your own, [give it one in its settings](server.md#write-speech-down). [How well each one writes](evals.md#how-well-speech-is-written-down) is measured.

Check the licences before you sell something with them. Nemotron 3.5 ASR and TinyASR allow it. For FastConformer, NVIDIA [points to its general terms](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_en_fastconformer_hybrid_large_streaming_80ms).

## Say the answers aloud

Any model can speak. Each sentence it writes goes to a small voice, inside the server and on the processor. Apps get speech only [if they ask for it](protocol.md#speech-out).

`openpersist up` does this by itself, with [Pokka Mini](https://huggingface.co/bgub/pokka). It speaks 14 languages: Arabic, Chinese, Czech, English, French, German, Hindi, Italian, Korean, Persian, Portuguese, Russian, Spanish and Ukrainian. We have only tried English.

For another language, take Supertone's Supertonic 3. In our tries it said amounts such as "$84.02" wrong. It speaks 31 languages: Arabic, Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hindi, Hungarian, Indonesian, Italian, Japanese, Korean, Latvian, Lithuanian, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish, Swedish, Turkish, Ukrainian and Vietnamese.

| Option | |
| --- | --- |
| `openpersist up` | Pokka Mini, 162 MB |
| `openpersist up --voice supertonic-3` | Supertonic 3, 145 MB |
| `openpersist up --voice none` | Text only |

On a server of your own, [give it one in its settings](server.md#give-a-model-a-voice).

Pokka Mini needs Python 3.12 or newer, and doesn't run on a Mac with an Intel chip or on Windows on ARM. There, `openpersist up` takes Supertonic 3.

Pokka is under the Apache licence, and [its voices](https://github.com/bgub/pokka/blob/main/docs/voice-attribution.md) are CC0, CC BY or Apache, so some want their makers named. [Supertonic's licence](https://huggingface.co/Supertone/supertonic-3), OpenRAIL-M, allows commercial use and forbids some harmful uses. Read it before you sell something with it.

## What makes a model work well

- **It takes pictures and calls functions.** Without the first it can't watch, without the second it can't act.
- **It answers without thinking first.** [Some can't](#models-that-think-first).
- **It starts to answer soon.** That matters more here than how fast it writes, because most answers are short.
- **It is good enough at your job.** Small models miss small buttons and lose track of long lists. Try yours before you count on it.

[Check the speed](evals.md#check-speed) of any model on your own server with one command.
