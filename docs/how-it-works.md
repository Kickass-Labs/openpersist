# How it works

Your app opens one connection and keeps it open. Everything goes through it, in both directions, for as long as the session lasts.

![Your app sends video, sound and text to openpersist over one open connection. openpersist shows the model what matters now. The model's words and function calls come back the same way, and your app carries the calls out.](how-it-works.svg)

| Part | What it does |
| --- | --- |
| Your app | Sends what it sees and hears. Carries out the function calls. This is your code, or an [open source agent](agents.md) |
| openpersist | Keeps the session: notices when someone stops talking, picks what the model is shown, checks each call, saves what happened, and picks up after a break |
| Model | Any open model that takes pictures, running in [llama.cpp, vLLM, Ollama or LM Studio](models.md). It never talks to your app itself, so you can change it without changing your app |

All three can be on one computer, or each somewhere else.

## From a frame to an action

1. **Your app sends frames** whenever the screen or camera changes. The server keeps the newest one.
2. **Someone speaks or types.** Half a second of silence ends what was said, and starts an answer. Text starts one when your app asks for it. If you turn it on, the model is also asked [while someone is still speaking](protocol.md#acting-while-someone-speaks), and can act before they finish.
3. **The model gets a short prompt:** your instructions, your functions, what was said and done so far, and the newest frame. The model server still remembers the beginning, so it only reads what is new.
4. **The answer streams back** while the model writes it: words, or a call to one of your functions. The arguments of a finished call always fit your function's schema.
5. **Your app carries out the call** and sends back the result with a fresh frame. The model doesn't wait for functions that you mark to run [in the background](python.md#let-something-run-in-the-background).
6. **The model goes on** from there, until the job is done. If there is nothing to do yet, it can choose to keep watching. It then looks again when the screen changes, and reads [a note](protocol.md#notes-to-the-model) that it does.

Speaking stops an answer that is being written, so you can interrupt it. If you turn on [`duplex`](protocol.md#talking-over-the-model), it joins the answer instead.

If you ask for [speech](protocol.md#speech-out), a small voice model says each sentence as soon as the model has written it.

## Why not a screenshot loop?

Most agents take a screenshot, send everything to a model, wait, act, and start over. A live session is different in three ways:

- **It reads less.** The session stays put, so the model server doesn't read the same prompt from the start each time.
- **It can listen, and be interrupted.** Sound and frames keep coming in while the model answers.
- **It survives.** The session lives on the server and not in one request.

## How fast it is

Measured with everything on one computer and one session. These are medians.

| What you wait for | Gemma 4 12B on an RTX 4080 | Gemma 4 E4B on a MacBook, M2 Pro with 16 GB |
| --- | --- | --- |
| After a new picture and a request, a function call begins | about 180 ms | about 1,100 ms |
| The function call is complete | 230 ms | 1,300 ms |
| After a spoken question, once the pause is noticed, the answer is complete | about 360 ms | about 1,500 ms |

With llama.cpp, the model writes only the parts of a call that can differ, once it has made such a call. Saying yes or no about a new picture then takes 160 ms on the RTX 4080 instead of 340. For everything else, Gemma 4 12B and E4B get a small model beside them on NVIDIA cards, which guesses the next few words, so that a click takes 220 ms instead of 360. With your own llama.cpp, `--spec-type draft-mtp` turns that on. After a few seconds without work, a graphics card slows itself down, and the next look takes up to 270 ms longer.

About 12 ms of a call is [openpersist and the way through it](benchmarks.md#without-the-model). The rest is the model, and most of it is reading the new picture. So a faster model or GPU makes it faster. If the server is somewhere else, add the way there and back. [Measure your own](evals.md#check-speed).

## When something breaks

Wi-Fi drops, laptops sleep and servers restart. Each step is saved before the next one depends on it, so the session goes on where it was:

- Our clients notice a dead connection within about five seconds, also when a laptop changes its network, and connect again by themselves for up to a day. Other agents do with [`openpersist up` beside them](server.md#an-agent-that-stops-when-the-line-breaks).
- What you said and was not confirmed is sent again. It is never added twice.
- A function that already ran is not run again. Its result is sent once the connection is back.
- A call that arrives after more than three seconds without a connection isn't carried out: the screen may have changed. The model looks again and decides anew.
- If your whole app was restarted, it can [pick the session up by its id](python.md#pick-a-session-up-again). The model is then told that the last call may or may not have happened, so that it checks first.

What was said out loud meanwhile is heard once the connection is back, up to the last minute. Movement between two answers is lost.

## What is saved

Your instructions and functions, what was said, the answers, the calls and their results. On your own computer they are in one file. **Frames and recordings are never saved.** What someone said out loud is saved in words.

## Long sessions

A model can only take in so much. When a session gets long, the older half drops out of what the model sees, and the last ten things that the user said stay. Put what must always hold in the instructions. [More about the limits](protocol.md#long-sessions).

## What it doesn't do

- **It is not an agent.** It has no opinion about what your app does. You bring the functions.
- **It doesn't train or change models.**

## Where things are in the code

| Part | Where |
| --- | --- |
| Python client | `src/openpersist/client/session.py`, `tools.py` |
| Client for web pages | `web/openpersist.js` |
| The live session | `src/openpersist/server/conversation.py`, `audio.py` |
| Saved sessions | `src/openpersist/server/store.py` |
| Models, and how each model server is found and asked | `src/openpersist/server/models.py`, `engine.py`, `platforms.py` |
| `openpersist up` | `src/openpersist/server/local.py` |
| Who may connect | `src/openpersist/server/door.py` |
