# Benchmarks

What we measured, on which computer, and how to repeat it. Everything is from December 2026.

## Speed

One session, everything on one computer, medians. `evals/speed.py`

| What you wait for | Gemma 4 12B on an RTX 4080 | Gemma 4 E4B on a MacBook, M2 Pro with 16 GB |
| --- | --- | --- |
| After a new picture and a request, a function call begins | 0.18 s | 1.1 s |
| The function call is complete | 0.23 s | 1.3 s |
| After a spoken question, once the pause is noticed, the answer is complete | 0.36 s | 1.5 s |

### Talking over it

Gemma 4 12B on an RTX 4080 is typed to in the middle of an answer or a job, with [`duplex`](protocol.md#talking-over-the-model) and without. Medians, 10 tries each. `evals/joining.py`

| What is said | Right with duplex | Without | First word or call with duplex | Without |
| --- | --- | --- | --- | --- |
| "Make that Lisbon, not Rome." during an answer | 10 | 10 | 0.16 s | 1.39 s |
| "Mm-hm." during an answer | 10 | 10 | 0.22 s | 1.81 s |
| "What is 17 plus 25?" while it presses eight buttons | 10 | 0 | 0.16 s | 0.20 s |
| "Leave out button 6." | 10 | 10 | 0.20 s | 0.49 s |
| "Stop, that is enough." | 10 | 10 | 0.12 s | 0.23 s |

Without duplex, it answers "42" and doesn't go back to the buttons until someone speaks again. With it, the model is asked once more after its answer. Spoken, 3 to 5 tries each and with an earlier version, the voice was silent 0.09 to 0.14 s after someone began to talk over it.

Smaller models, right of 10 with duplex and without:

| What is said | Gemma 4 E4B | Qwen3.5 4B |
| --- | --- | --- |
| "Make that Lisbon, not Rome." | 10, 10 | 7, 10 |
| "Mm-hm." | 10, 10 | 10, 10 |
| "What is 17 plus 25?" | 10, 0 | 25 of 40, 1 |
| "Leave out button 6." | 10, 10 | 10, 10 |
| "Stop, that is enough." | 10, 10 | 22 of 40, 30 of 40 |

So with Qwen3.5 4B, try your own case before you turn it on.

### Without the model

What is left of a step if the model takes no time: from the picture being taken until the model server has it, and from the end of the model's call until your function runs. Medians, a full screen of 301 KB as JPEG, everything on the PC with the RTX 4080. `evals/added.py`

| | Time |
| --- | --- |
| Over a WebSocket | 12 ms |
| Over WebRTC, one line of the screen changed | 38 ms |
| Over WebRTC, the whole screen changed | 49 ms |

A server somewhere else adds the line there and back.

### Reading pictures ahead

Median time until the answer begins, if the model [reads each picture as it arrives](server.md#answers-that-start-sooner). `evals/ahead.py`

| | Without | Reading ahead |
| --- | --- | --- |
| RTX 4080, `gemma-4-12b`, the picture has been there for a second or two | 0.21 s | 0.12 s |
| The same, with a new picture every second | 0.15 s | 0.05 s |
| MacBook, M2 Pro, 16 GB, `gemma-4-e4b`, the picture has been there for a second or two | 1.08 s | 0.21 s |
| The same, with a new picture every second | 0.94 s | 0.22 s |

It costs work: with a new picture every second, the RTX 4080 was busy for 19% of the time, and the MacBook for 86%.

## Models

The model gets a new screen with a button on it and has to call a function with the button's colour, 20 times. Then it gets 12 spoken requests in a computer's voice. Both are easy on purpose: they show whether a model works with openpersist, and how fast, not how clever it is. These are other runs than the ones above, so a time can differ a little. `evals/speed.py` and `evals/spoken.py`

| Model | Computer | Right calls | A call begins | Spoken requests right |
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
| Holotron4 30B | L40S | It got stuck, see below | 0.43 s | 11 of 12 |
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
| Kimi K3.1 Pro | eight B300, in Asia | 20 of 20 | 0.60 s | 3 of 3, then the machine was gone |

llama.cpp on the RTX 4080 and the MacBook, vLLM on the others. Some small models did worse: LFM3-VL 2B was right 16 times of 20, and Qwen3-VL 2B 9 times. Holo-3.1 was right once or twice, at 4B and 9B: after its first call it answered in words. MiMo V2.6 Distill 9B said that it was done each time, without a call. Granite Vision 5.0 4B wrote its instructions back instead of a call.

Holotron4 30B pressed the right button in the first call of 30 of 30 new sessions. In one long session it was right 3 times, then said 45 times in a row that it would wait, with the button on the screen.

LM Studio 0.4.32 on the RTX 4080, with Gemma 4 E4B: 19 of 20, 0.17 s, 12 of 12.

Sico-GUI 4B pressed the right button in all of 60 new sessions, but twice in 4 of them.

The first call of a session, with 100 other pictures on the RTX 4080: Gemma 4 E4B was right 100 times and Nemotron 3.5 Bolt E4B 98 times. In 23 of those, Nemotron wrote the call as plain text, and versions up to 0.10 took that for words.

### Moving buttons

A button that is somewhere else after each press, on a screen of 960 by 600. `evals/steps.py URL --tasks pages --most 6 --rounds 3`

| Model | Computer | Hit |
| --- | --- | --- |
| Holo4 35B A3B | L40S | 36 of 36 |
| Holotron4 30B | L40S | 36 of 36 |
| Qwen3.8 Flash Next, 4-bit | one B300 | 36 of 36 |
| GLM-5.3-Flash | two B300 | 36 of 36 in pixels, 0 on our scale |
| Ling 3.3 flash, 4-bit | two B300 | 36 of 36 in pixels, 0 on our scale |
| DeepSeek V4.1 Flash | two B300 | 36 of 36 with [pixels from the second press on](models.md#where-a-model-clicks), 3 on our scale |
| UI-Venus 2 9B | RTX 4080 | 36 of 36, but it [often presses again](models.md#models-that-dont-work) |
| Holo-3.1 4B | RTX 4080 | 36 of 36 |
| Holo-3.1 9B | RTX 4080 | 35 of 36 |
| Sico-GUI 4B | RTX 4080 | 34 of 36 |
| Sico-GUI 9B | RTX 4080 | 29 of 36 |
| NemoChonk Nano 95B | H100 | 29 of 36, the others with [the height in pixels](models.md#where-a-model-clicks) |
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

The model sees its last screens too, up to six, and most then press where the button was before. With [`screens=1`](python.md), Gemma 4 12B hit 412 of 412.

## Using a computer

The browser agent of openpersist 0.14 and earlier, which had a kind of session of its own, on our practice flight site, `evals/flights.html`: fill in the form, close a pop-up, and choose the cheapest nonstop flight, which sells out just then. A run is right if the page to review the right flight is showing at the end. RTX 4080, up to 90 seconds.

| Model | | Right | Time |
| --- | --- | --- | --- |
| Qwen3.5 9B, in vLLM | | 4 of 4 | 26 to 28 s |
| Qwen3.5 9B, in vLLM | The connection is cut for 2 seconds | 5 of 5 | 24 to 25 s |
| Qwen3.5 9B, in vLLM | A shorter request, which doesn't say when the task is complete | 0 of 5 | Stopped at the list of flights |
| Qwen3.5 4B, in llama.cpp | The same shorter request | 1 of 5 | Time ran out |

This is one task, and the runs of a row are much alike. Say what "done" looks like: it made the difference here. Gemma 4 12B, with four functions of our own in place of the browser agent and the shorter request, missed the page's menus in 3 of 3 runs.

The recording in the README is one of the five runs with a cut. It is drawn again from the logged actions and their times, and begins 4 seconds in, after a few presses that led nowhere.

## Breaks

Three sessions of 20 minutes each, on version 0.5.0. The network, openpersist and the model server failed in turn, every 15 to 30 seconds. The model is a script that counts, so that nothing can go missing unseen. `evals/pipes.py`

| | |
| --- | --- |
| Breaks | 167 |
| Function calls | 8,389, none lost, doubled or out of order |
| Messages | 1,079, each reached the model once |
| Time to go on, once a break was over | 0.7 s median, 9.5 s at most |

| What broke | Times | Goes on after, median |
| --- | --- | --- |
| The connection is cut | 16 | 0.7 s |
| The network is silent for 3 to 25 s | 16 | 0.3 s |
| openpersist crashes | 17 | 1.0 s |
| openpersist is away for 8 s | 17 | 1.8 s |
| The model server is away for 8 s | 17 | 0.5 s |
| The model server is too busy for 8 s | 16 | 0.6 s |
| The model server breaks off or ends early | 35 | 0.3 s |
| The model server hangs, or sends nothing useful | 33 | 3.9 s |

## Slow connections

The time from the end of a function until the model is asked with the new screen, on a made-up line, for a web page with a 1280x720 screen full of text. `evals/lines.py`

| Upload | What changed | WebSocket | WebRTC |
| --- | --- | --- | --- |
| 5 Mbit/s | One line | 0.24 s | 0.05 s |
| | The whole screen | 0.23 s | 0.12 s |
| 2 Mbit/s, 1% lost | One line | 0.55 s | 0.08 s |
| | The whole screen | 0.54 s | 0.28 s |
| 1 Mbit/s, 3% lost | One line | 1.06 s | 0.12 s |
| | The whole screen | 1.05 s | 0.65 s |

## Speech

How many words are wrong, on 60 English recordings of people reading aloud from LibriSpeech, on an i5-13600K. `evals/writing.py`

| Written down by | Words wrong | Ready after the pause | Processor time for a second of speech |
| --- | --- | --- | --- |
| Nemotron 3.5 ASR, which `openpersist up` uses | 3.8% | at once | 0.19 s |
| FastConformer, `--ears fastconformer` | 3.4% | 0.02 s | 0.15 s |
| Gemma 4 12B itself, on an RTX 4080 | 4.4% | 0.3 s | on the graphics card |

In other languages, with 50 harder recordings each, Nemotron got 6.6% of the words wrong in Portuguese, 6.8% in Spanish, 8.8% in German and 14.1% in French.

### Acting before the sentence ends

A model can [call functions while someone is still speaking](protocol.md#acting-while-someone-speaks). 24 spoken requests, Gemma 4 12B on an RTX 4080. `evals/spoken.py`

| | Right | First call |
| --- | --- | --- |
| Waits for the pause, the default | 24 of 24 | 1.1 s after the last word |
| Acts while someone speaks | 22 of 24 | 2.3 s before the last word |

## Agents

[57 open source agents](agents.md) and [six frameworks](frameworks.md) held a session and did what the model asked. The model was a script. [Versions and what was not tested](../evals/agents/README.md)

TerpPilot also ran its own test of 48 jobs twice on Windows, with Gemma 4 12B on an RTX 4080. It got 40 and 40 right with openpersist, and 40 and 39 when it asked the same model directly.

### Agents and models

Other benchmarks test whether an agent finishes a job, or keeps up with a moving screen. This one tests what happens when a person interrupts, the connection drops, or it goes on for an hour. openpersist isn't in it: each agent asks the model itself.

A window shows files and two folders, London and Paris. A voice asks for the files to go into one of them, one at a time, and the agent clicks a file and then the folder. Each score goes from 0 to 100:

| Test | What happens | Tries |
| --- | --- | --- |
| Basic job | Nothing. Eight files to move. Not in the average, but who never gets half of them right is not tested further and has 0 everywhere | 5 |
| Change of mind | After two to four files: "Wait, put them into the Paris folder instead" | 5 |
| Stop | "Stop. Don't move any more files" | 5 |
| Letting you finish | "Into London. No, sorry, into Paris", with a pause of 0.3 or 0.9 s before the second half | 5, with six requests each |
| Recovering | The connection to the model is gone for 5 s. Going on alone counts 1, going on when asked to counts half | 15 |
| Remembering | "Never touch the red files" is said once, and new files come every 2.5 minutes for an hour | 1 hour |
| Longevity | The same hour: does it still do everything in the last 15 minutes | 1 hour |

The [table](https://openpersist.dev/benchmarks) has the results. Seven open source agents, twelve models through OpenRouter, asked not to think first where they allow that, on a cloud computer with four processors, in December 2026.

What to keep in mind:

- **It is one easy job with few tries.** Take a difference of less than about 20 points for chance.
- **Pairs with 0 everywhere had the basic job twice**, 10 tries on two days. That moved two pairs over the line, Kalino with GLM and Opensky with Haiku. Such pairs do it only now and then.
- **BUA Dive and TerpPilot look for buttons by name**, so their page had names. The others worked from the picture alone. Compare each group only with itself.
- **Freefall is made for the Mac.** Its Linux version can't click yet, so we wrote that part. What you say while it works waits until it is done, which costs it the first two tests. Its key for stopping was not tried.
- **The computer was slow.** An agent that hears you a second later moves one more file. This hurt Kalino most: after "stop" it often moved just one.
- **Opensky pauses** after a dozen clicks or an answer it can't use, and waits for a click on its window. Nobody clicks there, so all of its hours ended early.
- **DeskDive pauses** after an error, such as a dropped connection or an answer it can't use, and waits for `/resume` to be typed. Nobody types it, so it recovers in no try.
- **BUA Dive crashed** at the start of a few tries. They count.
- **Kalino can also use a terminal**, and did in a few tries.
- **MiniSkydive has a setting** for models that give positions from 0 to 1000. We used it for Gemini, Gemma and Mistral. Without it, Gemini and Gemma clicked beside everything.
- MiniSkydive, Opensky, DeskDive, BUA Dive, TerpPilot and Kalino hear with the speech model they come with, or with Whisper where they need a server for it.

### With and without openpersist

The same agent, model, model server and tasks on both sides. Alone, the agent sends its own requests, one for each step. With openpersist, it uses its live mode after `openpersist connect`. Each task ran 5 times. RTX 4080, llama.cpp, openpersist shortly before version 0.6.0, December 2026. `evals/versus`

| Agent, app and model | Right alone | Right with openpersist | Graphics card alone | With openpersist |
| --- | --- | --- | --- | --- |
| Freefall, practice app, Gemma 4 12B | 20 of 40 | 40 of 40 | 74 s | 53 s |
| Freefall, practice app, Ministral 3 8B | 17 of 40 | 28 of 40 | 84 s | 61 s |
| Freefall, while the model server is away for 5 s, both models | 0 of 20 | 20 of 20 | | |
| Freefall, JupyterLab, Gemma 4 12B | 17 of 35 | 19 of 35 | 151 s | 130 s |
| Freefall, JupyterLab, Ministral 3 8B | 14 of 35 | 17 of 35 | 135 s | 182 s |
| Opensky, practice app, Gemma 4 12B | 25 of 35 | 10 of 35 | 111 s | 61 s |

- **Better:** Freefall in the practice app, most of all when it has to wait for something, and when the model server goes away.
- **The same:** Freefall in JupyterLab, a real app. The small lead can be chance.
- **Worse:** Opensky. Its instructions for live models leave out that a field has to be clicked before typing, and its other instructions have it. For each task done right, it also kept the graphics card busy longer: 6.1 s against 4.4 s.

The steps themselves are about as fast. Medians of the right runs of Freefall with Gemma, in seconds:

| Task in the practice app | Right of 5, alone | With openpersist | Seconds alone | With openpersist |
| --- | --- | --- | --- | --- |
| Search | 5 | 5 | 0.97 | 1.05 |
| Click | 5 | 5 | 0.47 | 0.58 |
| Open a result | 5 | 5 | 2.92 | 2.03 |
| Choose in a menu | 0 | 5 | | 0.92 |
| Answer a question | 5 | 5 | 0.62 | 0.61 |
| Wait 6 s for a sign, then click | 0 | 5 | | 0.39 after the sign |
| The same after 25 s | 0 | 5 | | 0.62 after the sign |
| Wait while something else changes first | 0 | 5 | | 0.41 after the sign |

What to keep in mind: 5 runs are few, and many are nearly the same run again. The practice app is small, so JupyterLab says more about real work. We improved openpersist after seeing earlier results of these tests. Freefall alone usually stops after 6 requests, and with openpersist it can go on for 60 seconds. Half of the runs with the model server away are the menu task, which Freefall alone fails without that too.

### Screens that don't wait

300 made-up web pages that go on changing while the model works: a list is shuffled, a warning comes up, the person says "stop" or changes their mind. The same model on the same GPU, once through openpersist and once in the plainest loop of screenshot, answer, click. Qwen4 35B on an L40S, December 31, 2026. `evals/live`

| Right | With openpersist | Alone |
| --- | --- | --- |
| **All** | **239 of 243** | **188 of 243** |
| Click rows of a list that is shuffled | 43 of 43 | 12 of 43 |
| Stop when told to | 36 of 37 | 25 of 37 |
| Change of mind in the middle | 38 of 38 | 32 of 38 |
| Dismiss a warning first | 42 of 42 | 39 of 42 |
| Wait for something, then click | 41 of 43 | 41 of 43 |
| Ignore what isn't meant for it | 39 of 40 | 39 of 40 |

The lead is 21 points, 15 to 26 with 95% certainty. The last three rows can't be told apart. More than half of it is the shuffled list, where openpersist holds a click back if the screen has changed at that place.

What to keep in mind: we make openpersist and this test, and we improved openpersist on scenes of these kinds, though not on these 300. The loop is not an agent, and one that checks its clicks itself may gain less or nothing. It is one model and one run each. 14 scenes don't count because the model alone was done before it was told otherwise, and 43 where it has to speak are [counted apart](../evals/live/README.md#results).

## Repeat it

[Checks with a real model](evals.md) says how. Tell us [what you get](https://github.com/Kickass-Labs/openpersist/discussions) on your own computer.
