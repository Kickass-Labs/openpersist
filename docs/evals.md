# Checks with a real model

These need a copy of the repository and the `dev` packages: `pip install -e '.[dev]'`. Most also need a running server. Those that open a web page need Chromium: `playwright install chromium`.

`load.py` and `flights.py` ask for the model `qwen3.5-9b`. If your server has another one, name it with `--model`.

## Check whether a model keeps up

`evals/live` has 300 pages that change while the model works, a runner for a model alone and one through openpersist, and the rules by which we call one better. [How to run it](../evals/live/README.md)

## Check load

This needs nothing else using the GPU, and a server with `MAX_SESSIONS=8`.

```
python evals/load.py ws://127.0.0.1:8080
```

## Check how it copes with a complex page

This plays `evals/flights.html`, a practice flight site, because the real ones change every day and two runs could not be compared. The model fills in a form, reads a list of fares and stops on the page to review the right one. It has three levels: `plain`, `changing` (a pop-up opens and the best fare sells out) and `corrected` (the person changes the city or date partway through).

```
python evals/flights.py --record videos
```

Each of the 4 variations of a level is played 3 times live and 3 times frozen, where the page's clock stops while the model thinks. With fewer tries there is no verdict, because one run says little.

| Result | What it points at |
| --- | --- |
| Fails live and frozen | The model's judgement |
| Passes frozen, fails live | Speed, or choosing the wrong moment |
| Passes both | A harder test is needed |

A run passes on what the page shows at the end, not on what the model says, and any press on Book fails it. The output also says how far each run got, out of 6 steps. Live runs take at most 72 minutes with nothing else using the GPU, and frozen runs usually less. For a quick look, add `--levels plain --tries 1 --frozen-tries 1`. To check that a task is fair, play it yourself with `--by-hand changing --variations 2`.

`counting.py` checks a running service: a model counts through a function while you restart the service, and no number may be missing or doubled.

```
python evals/counting.py ws://127.0.0.1:8080 --model qwen3.5-9b --restart "COMMAND THAT RESTARTS IT" --times 3
```

`pipes.py` needs no GPU and no real model. It runs a long session through the real service while the network, the service and the model server fail in turn, and says what was lost or repeated, how soon the session went on, and what delay the pipes add. Run it after every change to the service or to one of the clients.

```
python evals/pipes.py --minutes 10
python evals/pipes.py --minutes 10 --web     # the app is a web page in Chromium; needs Playwright
python evals/pipes.py --minutes 1 --every 0 --bandwidth 0.12 --delay 0.1      # a slow line, without faults
```

`survives.py` disturbs one short session at a time, with a stand-in for the model: the network changes, someone speaks while it is away, a button moves, or "stop" comes while five calls wait. It says what came of each with the Python client, a web page, and `openpersist up` beside an agent.

```
python evals/survives.py
python evals/survives.py --clients beside --only speech
```

## Check talking over it

`joining.py` types to a model in the middle of an answer or a job: a changed wish, a question, "stop". It needs no running server, only the address of llama.cpp or vLLM, and tries everything with and without `duplex`.

`talkover.py` does the same aloud, over the voice of a running `openpersist up`, and also says "mm-hm" and coughs.

```
python evals/joining.py --engine http://127.0.0.1:8081 --model gemma-4-12b
python evals/talkover.py --times 5
```

## Check speed

This measures one session on a server that already runs, such as `openpersist up`: how soon a function call begins and is whole, and how soon the answer to speech is. Nothing else should use the computer meanwhile.

```
python evals/speed.py gemma-4-12b --speech evals/speech/status.wav
```

This compares answers with and without [reading ahead](server.md#answers-that-start-sooner). Give it the address of a llama.cpp or vLLM server. `evals/ahead_probe.py` asks that server alone, without openpersist.

```
python evals/ahead.py http://127.0.0.1:8106 --kind llama.cpp
```

This needs no model. It measures what is left of a step when the model takes no time, with and without openpersist in between.

```
python evals/added.py --ways direct websocket webrtc --pictures line page
```

This measures how long after the last sound the answer to speech is there. It needs the folder of a speech model. The model that answers is a stand-in that takes 0.25 s.

```
python evals/pause.py --speech-model FOLDER --ahead
```

## Check waiting

This asks the model to speak up, or to press a button, once something appears on the screen. It counts how often that comes too early, in time or never. Give it the address of a llama.cpp or vLLM server.

```
python evals/waiting.py http://127.0.0.1:8106 --kind llama.cpp
```

## Check speech

The recordings in `evals/speech` were made with espeak-ng's `en-us` voice. `python evals/hearing.py` needs no model. It plays recordings with noise under them and counts how often the service notices exactly when someone starts and stops.

This sends a new screen with a spoken request every few seconds, for several sessions at once. It needs a model that hears.

```
python evals/talking.py ws://127.0.0.1:8080 --model gemma-4-12b --sessions 1,2,4,8
```

This one compares the two ways to listen: how soon a function is called when someone asks for it and [goes on speaking](protocol.md#acting-while-someone-speaks). With `--stand-in` it needs no model.

```
python evals/early.py ws://127.0.0.1:8080 --model gemma-4-12b --early 0,300
```

With a stand-in that takes 0.3 s to write down speech and 0.33 s to answer, the call came 0.88 s after the request with 300 ms, about a second before the speaker stopped. Without it, the call came after 2.75 s, 0.9 s after they stopped (medians of 5).

This one says twelve requests with your computer's own voice and counts which functions were called, and how soon after the last word:

```
python evals/spoken.py ws://127.0.0.1:8080 --models gemma-4-12b --early 0,300
```

With Gemma 4 12B on an RTX 4080, each request said twice. Times are medians from the last word, and include the half second of silence that ends speech:

| | Waits for the pause: right | First call | Asked every 300 ms: right | First call |
| --- | --- | --- | --- | --- |
| Gemma hears and writes down speech itself | 24 of 24 | 1.39 s | 6 of 24 | 2.7 s before the end |
| Nemotron 3.5 ASR writes it down, Gemma gets words only (`openpersist up`) | 24 of 24 | 1.12 s | 22 of 24 | 2.3 s before the end |
| FastConformer writes it down, Gemma gets words only | 24 of 24 | 1.04 s | 20 of 24 | 2.3 s before the end |

`evals/writing.py` checks only the writing down, on recordings of people reading aloud from [LibriSpeech](https://www.openslr.org/12): how many words are wrong, and how soon they are there. It needs `pip install soundfile`, and `python evals/writing.py --help` says how.

`evals/aloud.py` lets the voice of `openpersist up` say a sentence in each of its voices and languages, and the speech model writes down what it hears. It tells whether the voice works on your computer, not whether it sounds good.

## How well speech is written down

These models are ready to unpack, in [sherpa-onnx's list](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models). All are from NVIDIA. Gemma is there to compare:

| Model | Languages | Wrong words | The last words come after | Processor time for a second of speech | Wrong words after 2 s of a sentence |
| --- | --- | --- | --- | --- | --- |
| Nemotron 3.5 ASR, 560 ms (`openpersist up`) | 28 | 3.8% | at once | 0.19 s | 8.0% |
| Nemotron Speech Streaming, 560 ms | English | 2.7% | at once | 0.20 s | 4.3% |
| FastConformer, 80 ms (`--ears fastconformer`) | English | 3.4% | 0.02 s | 0.15 s | 8.5% |
| Gemma 4 12B, on an RTX 4080 | many | 4.4% | 0.30 s | none | 21.5% |

With eight people speaking at once, half of them had their words at once and all within 0.19 s. The model takes 0.8 GB of memory.

Measured on 60 English recordings from LibriSpeech, people reading aloud with little noise, on an i5-13600K with two threads (`evals/writing.py`). "Processor time" is how long those two threads were busy. The English models were trained on LibriSpeech too, though not on these recordings, so count on more mistakes with other voices and in a noisy room. In 50 harder recordings for each language (FLEURS), Nemotron 3.5 ASR got 6.6% of the words wrong in Portuguese, 6.8% in Spanish, 8.8% in German and 14.1% in French. In a Japanese sample the first word was missing. [NVIDIA has measured](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) the others, with the most mistakes in Hungarian. The step in the name is how much sound a model waits for: with 560 ms, most sentences had no words yet after the first second, so an app that [acts while someone speaks](protocol.md#acting-while-someone-speaks) may do better with a shorter step.

### TinyASR

`--ears tinyasr-en` and the others, against the default. 60 recordings per language (FLEURS), all made equally loud, on a 2.1 GHz cloud server with one thread:

| | TinyASR | Nemotron 3.5 ASR |
| --- | --- | --- |
| Wrong words: English | 8.8% | 9.3% |
| Spanish | 6.7% | 7.6% |
| French | 9.1% | 12.5% |
| German | 8.1% | 11.3% |
| Words are there after 2 s of speech | 0.65 s | 0.74 s |
| after 4 s | 0.96 s | 0.71 s |
| after 8 s | 1.52 s | 0.72 s |
| Memory | about 0.3 GB | 1.0 GB |

The times count from the last sound, and include the half second of silence that ends speech. English and Spanish are too close to call. TinyASR reads its last sentence again in the pause, so a long one takes longer. Until then it has more words wrong than Nemotron and takes some of them back, so keep the default for an app that [acts while someone speaks](protocol.md#acting-while-someone-speaks).

## Check that other people's agents still connect

This needs no model and no GPU. It runs the model clients of 57 open source agents, such as Freefall and DeskDive, against the session service. How, and which agents work: [evals/agents](https://github.com/Kickass-Labs/openpersist/blob/main/evals/agents/README.md).

## Check it on a camera

This plays real footage that is not a screen: hands making tea, a robot arm, a basketball shot, and people who come and go. It checks what the model answers when someone asks, and what it notices by itself. It needs the `webrtc` package, downloads about 280 MB of clips the first time (CC BY 4.0, except the basketball one, which names no licence), and takes about 20 minutes.

```
python evals/watching.py http://127.0.0.1:8106 --kind llama.cpp --clips clips --out watching.jsonl
```

`--once` marks the functions that report something with [`openpersist.once`](python.md#once-for-each-time).

## Other checks

Each of these says at its top how to start it.

| In `evals` | What it checks |
| --- | --- |
| `lines.py` | How soon and how sharp a new screen arrives on a poor connection, over a WebSocket and over WebRTC. It needs no GPU |
| `several.py` | How soon an app can carry out each call of an answer that has several |
| `steps.py` | Whether a model works as well with more of its last screens in view |
| `again.py` | What [reactions without the model](server.md#reactions-without-the-model) save, and whether they are ever wrong. `screens.py` records real apps for it |
| `looks.py` | How long one look at a screen takes, and how often it is right. `faster.py` runs it for several settings of llama.cpp |
| `crowded.py` | Whether a session goes on when llama.cpp has no room left for its next picture |
| `resting.py` | Whether a graphics card is slower after a rest |
| [`versus`](https://github.com/Kickass-Labs/openpersist/blob/main/evals/versus/README.md) | An agent with and without openpersist |
