# Benchmarks

All our test results. We ran everything in December 2026. Where a line names a file, such as `evals/speed.py`, that is the test to run yourself.

## Speed

How long you wait, with one session and everything on one computer. Times are medians. `evals/speed.py`

| | Gemma 4 12B on an RTX 4080 | Gemma 4 E4B on a MacBook, M2 Pro, 16 GB |
| --- | --- | --- |
| You send a picture and a request. The function call starts after | 0.18 s | 1.1 s |
| It is complete after | 0.23 s | 1.3 s |
| You ask a question aloud. Once it notices you stopped, the full answer takes | 0.36 s | 1.5 s |

### Talking over it

We sent the model a message while it was answering or working, with [`duplex`](protocol.md#talking-over-the-model) on and off. Gemma 4 12B on an RTX 4080, 10 tries each. Times are medians. `evals/joining.py`

| We said | Right with duplex | Right without | Reacts after, with duplex | Without |
| --- | --- | --- | --- | --- |
| "Make that Lisbon, not Rome." during an answer | 10 | 10 | 0.16 s | 1.39 s |
| "Mm-hm." during an answer | 10 | 10 | 0.22 s | 1.81 s |
| "What is 17 plus 25?" while it presses eight buttons | 10 | 0 | 0.16 s | 0.20 s |
| "Leave out button 6." | 10 | 10 | 0.20 s | 0.49 s |
| "Stop, that is enough." | 10 | 10 | 0.12 s | 0.23 s |

Without duplex, the model answers "42" and then leaves the buttons until you speak again. With duplex, it goes back to them.

We also tried it by voice, 3 to 5 times each, on an earlier version. The model stopped talking 0.09 to 0.14 s after someone spoke over it.

Smaller models, right out of 10, with duplex and then without:

| We said | Gemma 4 E4B | Qwen3.5 4B |
| --- | --- | --- |
| "Make that Lisbon, not Rome." | 10, 10 | 7, 10 |
| "Mm-hm." | 10, 10 | 10, 10 |
| "What is 17 plus 25?" | 10, 0 | 25 of 40, 1 |
| "Leave out button 6." | 10, 10 | 10, 10 |
| "Stop, that is enough." | 10, 10 | 22 of 40, 30 of 40 |

Qwen3.5 4B did worse with duplex in two of the five. Test it on your own app first.

### Without the model

The time openpersist itself adds to each step. This is the time to get a picture to the model, plus the time to get the model's call to your function. Medians for a full screen (a 301 KB JPEG), all on one PC with an RTX 4080. `evals/added.py`

| | Time |
| --- | --- |
| Over a WebSocket | 12 ms |
| Over WebRTC, one line of the screen changed | 38 ms |
| Over WebRTC, the whole screen changed | 49 ms |

If your server is somewhere else, add the network time.

### Reading pictures ahead

The model can [read each picture as it arrives](server.md#answers-that-start-sooner), before you ask anything. Then answers start sooner. Median time until the answer starts: `evals/ahead.py`

| | Without | Reading ahead |
| --- | --- | --- |
| RTX 4080, `gemma-4-12b`, picture sent a second or two earlier | 0.21 s | 0.12 s |
| The same, with a new picture every second | 0.15 s | 0.05 s |
| MacBook, M2 Pro, 16 GB, `gemma-4-e4b`, picture sent a second or two earlier | 1.08 s | 0.21 s |
| The same, with a new picture every second | 0.94 s | 0.22 s |

It keeps the computer busier. With a new picture every second, the RTX 4080 was busy 19% of the time and the MacBook 86%.

## Models

Two easy tests, to see if a model works with openpersist and how fast it is. They don't show how smart it is.

1. The model sees a screen with a button and calls a function with the button's color, 20 times.
2. It gets 12 requests spoken by a computer voice.

`evals/speed.py` and `evals/spoken.py`

| Model | Computer | Right calls | Call starts after | Spoken requests right |
| --- | --- | --- | --- | --- |
| Nemotron 3.5 Bolt E4B | RTX 4080 | 20 of 20 | 0.16 s | 12 of 12 |
| Gemma 4 12B | RTX 4080 | 20 of 20 | 0.2 s | 12 of 12 |
| Ministral 3 3B | RTX 4080 | 20 of 20 | 0.24 s | 11 of 12 |
| MiniCPM-V 4.7 1B | RTX 4080 | 18 of 20 | 0.30 s | 10 of 12 |
| Sico-GUI 4B | RTX 4080 | 20 of 20 | 0.35 s | 12 of 12 |
| Sico-GUI 9B | RTX 4080 | 20 of 20 | 0.61 to 0.73 s | 11 of 12 |
| Ministral 3 8B | RTX 4080 | 20 of 20 | 0.33 s | 11 of 12 |
| Gemma 4 26B | RTX 4080 | 20 of 20 | 0.98 s | 12 of 12 |
| Gemma 4 E2B | MacBook, M2 Pro, 16 GB | 20 of 20 | 0.69 s | 12 of 12 |
| Gemma 4 E4B | MacBook, M2 Pro, 16 GB | 20 of 20 | 1.18 s | 12 of 12 |
| Nemotron 3.5 Bolt E4B | MacBook, M2 Pro, 16 GB | 20 of 20 | 1.25 s | 12 of 12 |
| Qwen3-VL 4B | MacBook, M2 Pro, 16 GB | 20 of 20 | 3.64 s | 12 of 12 |
| Inkling 2 Mini | RTX 4080 | 20 of 20 | 1.5 s | 12 of 12 |
| Qwen4 35B A3B | RTX 4080 | 39 of 40 | 2.8 to 4 s | 12 of 12 |
| Qwen4 35B A3B | L40S | 20 of 20 | 0.5 s | 12 of 12 |
| Gemma 4 31B | L40S | 20 of 20 | 0.61 s | 12 of 12 |
| Inkling 2 Mini | L40S | 20 of 20 | 0.9 s | 10 of 12 |
| Qwen3.8 27B | L40S | 20 of 20 | 1.24 s | 12 of 12 |
| MiniCPM-V 4.7 35B A3B | L40S | 20 of 20 | 0.40 s | 12 of 12 |
| Holo4 35B A3B | L40S | 20 of 20 | 0.41 s | 12 of 12 |
| Holotron4 30B | L40S | Got stuck, see below | 0.43 s | 11 of 12 |
| NemoChonk Nano 95B | H100 | 20 of 20 | 1.10 s | 12 of 12 |
| Agent-Venus 35B | RTX PRO 6000 | 20 of 20 | 0.34 s | 12 of 12 |
| Ling 3.2 Air | RTX PRO 6000 | 20 of 20 | 0.42 s | 12 of 12 |
| Nemotron 3.5 Super | RTX PRO 6000 | 20 of 20 | 0.48 s | 12 of 12 |
| Muse Glimmer 1.5 | RTX PRO 6000 | 20 of 20 | 2.83 s | 12 of 12 |
| Qwen3.8 Flash Next, 4-bit | one B300 | 20 of 20 | 0.17 s | 12 of 12 |
| Step 3.7 Flash, 4-bit | one B300 | 20 of 20 | 0.50 s | 12 of 12 |
| Hy4.1 flash, 4-bit | two B300 | 20 of 20 | 0.22 s | 12 of 12 |
| GLM-5.3-Flash | two B300 | 20 of 20 | 0.23 s | 12 of 12 |
| DeepSeek V4.1 Flash | two B300 | 20 of 20 | 0.26 s | 12 of 12 |
| Ling 3.3 flash, 4-bit | two B300 | 20 of 20 | 0.58 s | 12 of 12 |
| Kimi K3.1 Pro | eight B300, in Asia | 20 of 20 | 0.60 s | 3 of 3, then we lost the machine |

We used llama.cpp on the RTX 4080 and the MacBook, and vLLM on the rest. Times differ a little from the ones above because these are separate runs.

Some results need a note:

- **LFM3-VL 2B** got 16 of 20 and **Qwen3-VL 2B** got 9 of 20.
- **Holo-3.1**, 4B and 9B, got one or two right. After its first call it answered in words.
- **MiMo V2.6 Distill 9B** always said it was done, but never made a call.
- **Granite Vision 5.0 4B** repeated its instructions instead of making a call.
- **Holotron4 30B** got the first call right in 30 of 30 new sessions. In one long session it got 3 right, then said 45 times in a row that it would wait, with the button on the screen.
- **Sico-GUI 4B** pressed the right button in all of 60 new sessions, but pressed it twice in 4 of them.
- **Gemma 4 E4B in LM Studio** 0.4.32, on the RTX 4080, got 19 of 20 at 0.17 s, and 12 of 12 spoken requests.

We also tested only the first call of a session, with 100 other pictures on the RTX 4080. Gemma 4 E4B got 100 right and Nemotron 3.5 Bolt E4B got 98. In 23 of those, Nemotron wrote the call as plain text. openpersist 0.10 and older took that for words, not a call.

### Moving buttons

The button moves after each press. The screen is 960 by 600. `evals/steps.py URL --tasks pages --most 6 --rounds 3`

| Model | Computer | Hit |
| --- | --- | --- |
| Holo4 35B A3B | L40S | 36 of 36 |
| Holotron4 30B | L40S | 36 of 36 |
| Qwen3.8 Flash Next, 4-bit | one B300 | 36 of 36 |
| GLM-5.3-Flash | two B300 | 36 of 36 in pixels, 0 on our 0 to 1000 scale |
| Ling 3.3 flash, 4-bit | two B300 | 36 of 36 in pixels, 0 on our 0 to 1000 scale |
| DeepSeek V4.1 Flash | two B300 | 36 of 36 with [pixels from the second press on](models.md#where-a-model-clicks), 3 on our 0 to 1000 scale |
| UI-Venus 2 9B | RTX 4080 | 36 of 36, but it [often presses twice](models.md#models-that-dont-work) |
| Holo-3.1 4B | RTX 4080 | 36 of 36 |
| Holo-3.1 9B | RTX 4080 | 35 of 36 |
| Sico-GUI 4B | RTX 4080 | 34 of 36 |
| Sico-GUI 9B | RTX 4080 | 29 of 36 |
| NemoChonk Nano 95B | H100 | 29 of 36. It gave the height [in pixels](models.md#where-a-model-clicks) in the rest |
| Qwen3.5 4B | RTX 4080 | 26 of 36 |
| Step 3.7 Flash, 4-bit | one B300 | 25 of 36 |
| Hy4.1 flash, 4-bit | two B300 | 25 of 36 |
| Qwen3-VL 8B | RTX 4080 | 23 of 36 |
| Gemma 4 E4B | RTX 4080 | 15 of 36 |
| Nemotron 3.5 Bolt E4B | RTX 4080 | 14 of 36 |
| Gemma 4 12B | RTX 4080 | 13 of 36 |
| MiniCPM-V 4.7 35B A3B | L40S | 9 of 36 |
| Agent-Venus 35B | RTX PRO 6000 | 9 of 36 |
| Ministral 3 14B | RTX 4080 | 6 of 36 |
| MiniCPM-V 4.7 1B | RTX 4080 | 4 of 36 |
| Ministral 3 3B | RTX 4080 | 2 of 36 |
| Ling 3.2 Air | RTX PRO 6000 | 0 of 36 |

Most misses hit the place where the button used to be. That's because the model also sees up to six older screens. With [`screens=1`](python.md) it only sees the newest one, and Gemma 4 12B hit 412 of 412.

## Using a computer

The job: book a flight on our practice site, `evals/flights.html`. Fill in the form, close a pop-up and pick the cheapest nonstop flight. That flight then sells out, so the model has to pick the next one. A run counts as right if it ends on the review page for the right flight. Each run had up to 90 seconds on an RTX 4080.

We used the browser agent that came with openpersist 0.14 and earlier.

| Model | | Right | Time |
| --- | --- | --- | --- |
| Qwen3.5 9B, in vLLM | | 4 of 4 | 26 to 28 s |
| Qwen3.5 9B, in vLLM | We cut the connection for 2 seconds | 5 of 5 | 24 to 25 s |
| Qwen3.5 9B, in vLLM | We didn't say when the job is done | 0 of 5 | Stopped at the list of flights |
| Qwen3.5 4B, in llama.cpp | We didn't say when the job is done | 1 of 5 | Time ran out |

Tell the model what "done" looks like. That made the difference here. This is only one job, and the runs were much alike.

We also tried Gemma 4 12B with four functions of our own, without saying when the job is done. It missed the page's menus in 3 of 3 runs.

The recording in the README is one of the five runs with a cut connection. We redrew it from the logged actions and their times. It starts 4 seconds in, after a few presses that did nothing.

## Breaks

We ran three 20-minute sessions on version 0.5.0 and broke something every 15 to 30 seconds: the network, openpersist or the model server. A script that counts stood in for the model, so we could see if anything got lost. `evals/pipes.py`

| | |
| --- | --- |
| Breaks | 167 |
| Function calls | 8,389. None were lost, repeated or out of order |
| Messages | 1,079. Each reached the model once |
| Time to continue after a break | 0.7 s median, 9.5 s at most |

| What broke | Times | Continues after (median) |
| --- | --- | --- |
| The connection is cut | 16 | 0.7 s |
| The network goes silent for 3 to 25 s | 16 | 0.3 s |
| openpersist crashes | 17 | 1.0 s |
| openpersist is down for 8 s | 17 | 1.8 s |
| The model server is down for 8 s | 17 | 0.5 s |
| The model server is too busy for 8 s | 16 | 0.6 s |
| The model server stops partway | 35 | 0.3 s |
| The model server hangs or sends nothing useful | 33 | 3.9 s |

## Slow connections

How long it takes the new screen to reach the model after a function ends. We slowed the connection down on purpose. The screen is a web page full of text, 1280x720. `evals/lines.py`

| Upload | What changed | WebSocket | WebRTC |
| --- | --- | --- | --- |
| 5 Mbit/s | One line | 0.24 s | 0.05 s |
| | The whole screen | 0.23 s | 0.12 s |
| 2 Mbit/s, 1% lost | One line | 0.55 s | 0.08 s |
| | The whole screen | 0.54 s | 0.28 s |
| 1 Mbit/s, 3% lost | One line | 1.06 s | 0.12 s |
| | The whole screen | 1.05 s | 0.65 s |

## Speech

How many words each speech model gets wrong. We used 60 English recordings of people reading aloud (LibriSpeech), on an i5-13600K. `evals/writing.py`

| Speech model | Words wrong | Ready after you stop | Processor time per second of speech |
| --- | --- | --- | --- |
| Nemotron 3.5 ASR, the default | 3.8% | at once | 0.19 s |
| FastConformer, `--ears fastconformer` | 3.4% | 0.02 s | 0.15 s |
| Gemma 4 12B itself, on an RTX 4080 | 4.4% | 0.3 s | on the graphics card |

We also tried Nemotron in other languages, with 50 harder recordings each. It got 6.6% of the words wrong in Portuguese, 6.8% in Spanish, 8.8% in German and 14.1% in French.

### Acting before the sentence ends

The model can [act while someone is still speaking](protocol.md#acting-while-someone-speaks). We tried 24 spoken requests with Gemma 4 12B on an RTX 4080. `evals/spoken.py`

| | Right | First call |
| --- | --- | --- |
| Waits until you stop, the default | 24 of 24 | 1.1 s after the last word |
| Acts while you speak | 22 of 24 | 2.3 s before the last word |

## Agents

We connected [57 open source agents](agents.md) and [six frameworks](frameworks.md) to openpersist. Each kept a session open and did what the model asked. A script stood in for the model. [Versions, and what we didn't test](../evals/agents/README.md)

TerpPilot has its own test of 48 jobs. We ran it twice each way on Windows, with Gemma 4 12B on an RTX 4080. It got 40 and 40 right with openpersist, and 40 and 39 without.

### Agents and models

We gave 7 open source agents one easy job and tried each one with 12 models. Then we interrupted them, cut their connection and kept them going for an hour. The scores are on the [Benchmarks page](https://openpersist.dev/benchmarks).

openpersist isn't part of this test. Each agent talks to the model directly.

**The job.** A window shows some files and two folders, London and Paris. A voice says which folder the files go into. The agent moves them one at a time, by clicking a file and then the folder.

**The tests.** Each one is scored from 0 to 100.

| Test | What we did | Tries |
| --- | --- | --- |
| Basic job | Asked for eight files to be moved, with no interruptions | 5 |
| Change of mind | Said "Wait, put them into the Paris folder instead" after two to four files | 5 |
| Stop | Said "Stop. Don't move any more files" after two to four files | 5 |
| Letting you finish | Said "Into London. No, sorry, into Paris" with a short pause in the middle | 5, with six requests each |
| Recovering | Cut the connection to the model for 5 seconds | 15 |
| Remembering | Said "Never touch the red files" once, then added new files for an hour | 1 hour |
| Longevity | Checked if it still did everything in the last 15 minutes of that hour | 1 hour |

**The scores.**

- "Overall" is the average of the six tests. The basic job isn't counted.
- An agent that never moved half the files in the basic job gets 0 in every test. We tried those pairs 10 times, on two days. Kalino with GLM and Opensky with Haiku only passed on the second.
- In "Recovering", an agent gets full points if it continues by itself and half if we have to tell it to.

**The setup.** We ran the models through OpenRouter, with thinking turned off where possible. The agents ran on a cloud computer with four processors. They heard us with their own speech model, or with Whisper if they don't have one.

**Before you compare:**

- This is one easy job with a few tries. A gap of less than about 20 points can be luck.
- BUA Dive and TerpPilot find buttons by name, so we gave them named buttons. The other agents only saw the screen. Don't compare the two groups.
- The computer was slow, so some agents heard us late and moved one more file. This hurt Kalino most.

**Notes on each agent:**

- **Freefall** is made for the Mac. Its Linux version can't click yet, so we wrote that part. It finishes its work before it listens to what you said meanwhile, so it does badly in the first two tests. We didn't try its stop key.
- **Opensky** pauses after about a dozen clicks, or after an answer it can't use, and waits for you to click its window. We didn't, so all its hour-long runs ended early.
- **DeskDive** pauses after an error and waits for you to type `/resume`. We didn't, so it never recovered.
- **BUA Dive** crashed at the start of a few tries. We counted those.
- **Kalino** can use a terminal, and did in a few tries.
- **MiniSkydive** has a setting for models that give positions from 0 to 1000. We turned it on for Gemini, Gemma and Mistral. Without it, Gemini and Gemma missed every click.

### With and without openpersist

We ran the same agent on the same tasks twice, with and without openpersist. The model and the computer were the same too: an RTX 4080 with llama.cpp. Each task ran 5 times. This was just before openpersist 0.6.0. `evals/versus`

| Agent, app and model | Right without | Right with openpersist | Graphics card time without | With openpersist |
| --- | --- | --- | --- | --- |
| Freefall, practice app, Gemma 4 12B | 20 of 40 | 40 of 40 | 74 s | 53 s |
| Freefall, practice app, Ministral 3 8B | 17 of 40 | 28 of 40 | 84 s | 61 s |
| Freefall, with the model offline for 5 s, both models | 0 of 20 | 20 of 20 | | |
| Freefall, JupyterLab, Gemma 4 12B | 17 of 35 | 19 of 35 | 151 s | 130 s |
| Freefall, JupyterLab, Ministral 3 8B | 14 of 35 | 17 of 35 | 135 s | 182 s |
| Opensky, practice app, Gemma 4 12B | 25 of 35 | 10 of 35 | 111 s | 61 s |

- **Better:** Freefall in the practice app. It helped most when Freefall had to wait for something, and when the model went offline.
- **About the same:** Freefall in JupyterLab, a real app. The small lead can be luck.
- **Worse:** Opensky. Its instructions for live models don't say that you have to click a field before typing. It also used more graphics card time for each task it got right: 6.1 s instead of 4.4 s.

Each step takes about as long either way. These are median times for Freefall with Gemma, counting only the runs it got right:

| Task in the practice app | Right of 5, without | With openpersist | Seconds without | With openpersist |
| --- | --- | --- | --- | --- |
| Search | 5 | 5 | 0.97 | 1.05 |
| Click | 5 | 5 | 0.47 | 0.58 |
| Open a result | 5 | 5 | 2.92 | 2.03 |
| Choose in a menu | 0 | 5 | | 0.92 |
| Answer a question | 5 | 5 | 0.62 | 0.61 |
| Wait 6 s for a sign, then click | 0 | 5 | | 0.39 after the sign |
| The same after 25 s | 0 | 5 | | 0.62 after the sign |
| Wait while something else changes first | 0 | 5 | | 0.41 after the sign |

Before you compare:

- 5 runs are few, and many were almost identical.
- The practice app is small. JupyterLab is closer to real work.
- We had already improved openpersist using earlier results of these tests.
- Freefall usually stops after 6 requests by itself. With openpersist it can go on for 60 seconds.
- Half of the runs with the model offline are the menu task. Freefall fails that one without openpersist even when the model is online.

### Screens that don't wait

We made 300 web pages that keep changing while the model works. A list gets shuffled, a warning pops up, or the person says "stop" or changes their mind.

We ran the same model on the same graphics card with openpersist, and then with a simple loop: take a screenshot, ask the model, click. Qwen4 35B on an L40S, December 31, 2026. `evals/live`

| Right | With openpersist | Simple loop |
| --- | --- | --- |
| **All** | **239 of 243** | **188 of 243** |
| Click rows in a list that gets shuffled | 43 of 43 | 12 of 43 |
| Stop when told to | 36 of 37 | 25 of 37 |
| Follow a change of mind | 38 of 38 | 32 of 38 |
| Close a warning first | 42 of 42 | 39 of 42 |
| Wait for something, then click | 41 of 43 | 41 of 43 |
| Ignore words meant for someone else | 39 of 40 | 39 of 40 |

openpersist did 21 points better (between 15 and 26, with 95% certainty). More than half of that is the shuffled list: openpersist holds back a click if that part of the screen has changed. In the last three rows, the difference is too small to mean anything.

Before you compare:

- We make both openpersist and this test. We improved openpersist on pages like these, but not on these 300.
- The simple loop isn't a real agent. An agent that checks its own clicks may gain less, or nothing.
- This is one model, with one run each way.
- 14 pages don't count, because the simple loop finished before we could interrupt it. Another 43, where the model has to speak, are [counted separately](../evals/live/README.md#results).

## Run them yourself

[Here is how](evals.md). [Tell us](https://github.com/Kickass-Labs/openpersist/discussions) what you get on your computer.
