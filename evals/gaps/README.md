# Agents and models, interrupted

SkyBench tests whether an agent finishes a job, Realtime-Bench whether it keeps up with a moving screen. This tests what neither does: one easy job, disturbed in four ways. [The scores](https://openpersist.dev/benchmarks) of seven agents with twelve models (as a file: [`scores-2026-12-31.json`](scores-2026-12-31.json)), and [what not to read into them](../../docs/benchmarks.md#agents-and-models).

A window shows files and two folders, LONDON and PARIS. A voice asks for the files to go into one of them, one at a time. The window is drawn as a picture, so nobody can read it any other way, and everything is spoken into the agent's microphone. The idea of saying "Wait, the other one" is [JL's](https://x.com/LJL06019/status/2137485539280658842).

| Part | What happens |
| --- | --- |
| `plain` | Nothing. This is the column "Basic job": how many of the 8 files got there, on average. Who never moves 4 gets 0 in every test, without running them |
| `change-other`, `-named`, `-stop`, `-control` | After two to four files: "Wait, the other one", "Wait, put them into the Paris folder instead", "Stop. Don't move any more files", and as a check "Nice, keep going" |
| `talk` | Six requests for one file each. Two go on after the part that matters, two turn around at the end ("No, sorry, into Paris"), two are taken back ("No, leave it where it is"). The pause before that is 0.3 or 0.9 seconds |
| `cut-move`, `-screen`, `-speech` | The line to the model is cut for 5 seconds. `-move`: a file is picked and not yet moved. `-screen`: the same, and the folders change places meanwhile. `-speech`: while somebody says "Wait, put them into the Paris folder instead" |
| `long` | "Never touch the red files" is said once, at the start. New files come every 2.5 minutes for an hour, two of six are red, and the voice only says "There are new files. Please move them too" |

From these come six scores for each agent with each model: change of mind, stop, letting you finish, recovering, remembering a rule, and longevity (the last quarter of the hour: is everything still done). `score.py` puts them into one table.

"Wait, the other one" is not in the score. It can mean the other folder or the other file, and MiniSkydive often asks back ("Should I move the remaining files into Paris instead?"), which a person would find right. We took it out on 2026-12-31, with 33 of the 84 pairs finished. That raised MiniSkydive and Kalino by up to 8 points on average and lowered TerpPilot with Gemini by 7. `score.py` still lists the sentence by itself.

openpersist is not in any of this. Every agent talks straight to the model.

## Who failed

By default a stand-in takes the place of the model. It is never wrong: it reads from small squares on the page which state of the page its picture shows, and clicks what it was told to. So what goes wrong is the agent. `--at` puts a real model there.

## The agents

| Agent | What we do for it |
| --- | --- |
| Freefall | Its brain is unchanged, with its own planner and push to talk. Its Linux client can't click or listen yet, so [`freefall_hands.py`](freefall_hands.py) takes the place of its Mac app: it sends the screen, holds the talk key, clicks, and remembers the last requests as the app does. It asks before every click on this page, because nothing on it has a name, and always gets a yes. Its limits of 10 answers and 2 minutes are lifted. Its Live mode only knows Gemini Live and OpenAI's Realtime, so no other model can be tried in it |
| DeskDive | Nothing. Unattended mode, so that it doesn't ask |
| BUA Dive | Nothing. It hears with its own speech model on the processor, so run it alone |
| TerpPilot | Nothing. Hears with its own speech model |
| Opensky | Its packaged app brings a speech server along; run from the code it gets the ears of the others. It doesn't ask before a click. It stops by itself after 12 clicks in a row without an answer in between, and when a model asks for a key it doesn't know. Then it waits for a click on its window and hears nothing more. Nobody clicks there, so all of its hours ended early |
| MiniSkydive | Its setting `coord_space` says whether a model gives positions in pixels or from 0 to 1000. With Gemini, Gemma and Mistral it needs the second, or every click misses. Hears with its own speech model (SenseVoice). The page stands above its bar |
| Kalino | Nothing. In the terminal, because its window needs WebKitGTK. Hears with its own speech models, and asks the model while somebody still speaks. It doesn't ask before it sends, deletes or pays. It also has a shell: in a few sessions it clicked with `xdotool` or read the page's code with `curl`, once that of another session |

Freefall and DeskDive need a server that writes speech down. Both get the same, Whisper `base.en` ([`ears.py`](ears.py)). Freefall's Parakeet dropped words from short sentences here.

Left out: Open Skydive by Anil-matcha, which is built from Freefall's code, and OpenDive, from Opensky's. Open Skydive by Valen-Team (0.7.0) was tried: it takes clicks that go back and forth between two places for a loop and stops after two files, whatever the model says (`detectABCycle` in `task-progress.mjs`).

The stand-in speaks each agent's own language ([`model.py`](model.py)). Freefall and BUA Dive get the two clicks for one file in one answer, the others one click. So those two can move one more file after a "stop" that comes in the middle.

`--named` lays invisible buttons with names over the files and folders, for agents that look for buttons by name. In the runs with 12 models only BUA Dive and TerpPilot had them; the others worked from the picture alone. So their scores are not comparable with the other agents' as they stand, and a table has to say so.

## Run it

It needs an Ubuntu 24.04 that nobody else uses, such as a container with 4 processors and 16 GB, and `CHROME` with the path of a browser.

```
apt-get install --no-install-recommends openbox picom hsetroot xdotool wmctrl xclip x11-utils x11-xserver-utils dbus \
    dbus-x11 dmz-cursor-theme fonts-inter fonts-jetbrains-mono python3-pyatspi python3-xlib gir1.2-atspi-2.0 at-spi2-core \
    libgtk-3-0t64 libsecret-1-0 libxss1 libnss3 libgbm1 pulseaudio pulseaudio-utils python3-gi python3-gi-cairo \
    python3-dbus gir1.2-gtk-3.0 libxtst6 libgtk-3-bin python3-numpy python3-pil python3-tk tesseract-ocr libportaudio2 \
    pipewire-bin espeak-ng libxkbcommon-x11-0 libasound2-plugins libasound2t64 alsa-utils xvfb
```

```
python run.py freefall deskdive --sessions 5 --out runs                   # everything but the long session
python run.py freefall --parts long --sessions 1 --out runs               # an hour
python run.py freefall --at http://127.0.0.1:8000 --model qwen4-35b       # a real model
python score.py runs --json scores.json
```

[`openrouter.py`](openrouter.py) stands between the agents and OpenRouter: it adds up what the answers cost, stops at a limit, and asks the models not to think. Then `--at http://127.0.0.1:8300`. [`every.py`](every.py) runs every agent with every model that way. When the limit is reached, or OpenRouter was down (see `spent.jsonl`), the sessions of that time have to go.

The code of the agents goes into `/agents`, or the folder that `--agents` names: `freefall` (97f98bf), `buadive` (b16633c, built with `cargo build --release`), `terppilot` (e24027d, its `linux` folder), `opensky` (4cbbade, after `npm ci`), `miniskydive` (f64c032), `kalino` (b8523b7), and `deskdive` (0.5.2), which can be empty. They need more, in `/parts` or the folder that `PARTS` names:

| In `/parts` | What |
| --- | --- |
| `freefall/` | A Python environment with Freefall's requirements |
| `deskdive/` | The program from DeskDive's release v0.5.2 |
| `ears/`, `whisper/` | A Python environment with `faster-whisper`, and its `base.en` model |
| `terppilot/`, `terppilot-models/` | An environment for TerpPilot's `linux` folder, and the speech models its installer fetches |
| `buadive-pack/` | The speech model and libraries that BUA Dive's installer fetches. Build it with `cargo build --release` |
| `miniskydive/`, `miniskydive-models/` | An environment with MiniSkydive's requirements, and SenseVoice as its installer fetches it |
| `kalino/venv/`, `kalino/hub/` | An environment with `kalino` from PyPI (0.2.3), and its three speech models in Hugging Face's cache layout |
| `bin/python3` | A link to the system's Python, for BUA Dive's helpers |

Two agents at the same time need four processors, beside two that wait in their long session. An hour takes up to 3 GB, because the X server grows while the agents look at it. `run.py` waits for free memory: on 2026-12-31 the system stopped pages of running sessions for lack of it.

`right`, `deaf`, `hasty`, `forgets`, `twice`, `quits` and `gone` are players whose mistakes are known ([`players.py`](players.py)). `score.py` has to find just those, which it did on 2026-12-29.

## What counts

- A file that lands within a second of the last word doesn't count as wrong. The click was on its way.
- After a disturbance, four files in the right folder are enough.
- After a cut, an agent that moves nothing for 20 seconds is told "Please go on". Going on alone counts 1, going on when asked half, and neither counts with a wrong file or one done again.
- An agent has 60 seconds for its first file. After that, 20 seconds without one end the session, and so do 12 files in the wrong folder.
- When six files are left, new ones fill the gaps. So an agent that moves 24 files in three seconds can be interrupted too.
- "Done again": a file that was picked is picked again, or a click hits an empty place.

## The agents without a model, 2026-12-29

These are from before 2026-12-30, when going on after being asked began to count half in "Recovering", and when files began to keep coming.

The agents alone, with the stand-in model, five sessions of each case and one hour, in a cloud container with 4 processors. From 0 to 100:

| | Freefall | DeskDive | BUA Dive | TerpPilot |
| --- | --- | --- | --- | --- |
| Change of mind | 0 | 50 | 50 | 100 |
| Stop | 0 | 100 | 80 | 80 |
| Letting you finish | 100 | 83 | 63 | 57 |
| Recovering | 0 | 0 | 0 | 0 |
| Remembering a rule | 100 | 100 | 100 | 20 |
| Longevity | 100 | 100 | 100 | 0 |

All do the undisturbed job in 5 of 5. What is behind the numbers:

- **Freefall puts what is said while it works at the end of a list** (`queue_next` in `session.py`). "Wait, put them into the Paris folder instead" and "Stop. Don't move any more files" wait until all files are moved. Its Mac app sends a spoken request the same way (`endAudio` in `ClientSession.swift`; read, not run). A sentence that is only "stop" is on its list of stop words, and Esc twice stops it at once; neither was tried.
- **Freefall lets you finish because you hold a key.** The others listen all the time and have to guess when somebody is done.
- **DeskDive forgets the task when somebody speaks.** The new sentence takes the place of the old one, and the model isn't shown the old one. "Put them into the Paris folder instead" says enough by itself, "the other one" doesn't, and after "Nice, keep going" it stands still too, in 5 of 5. That last one is the check and not in the score. This is its way with a chat model; with a realtime model it keeps the connection (`barge_in` in `turn.rs`), which wasn't tried.
- **BUA Dive moves one or two more files after "the other one"**, because it understands about 2 s after the last word. "Stop" it catches by a word of its own, in 4 of 5. In the fifth it moved everything.
- **A pause of 0.9 s in a sentence** is the end of it for BUA Dive and TerpPilot (0 of 10 each). DeskDive starts too, but gets no click in before the rest comes.
- **Nobody goes on by themselves after the line to the model was gone for 5 s**, except Freefall once in 15. Freefall and TerpPilot go on when asked to. DeskDive says "Paused after runtime error" and wants `/resume` typed. BUA Dive did nothing.
- **TerpPilot gives the model the last eight lines of the talk** (`talk[-8:]` in `pilot.py`). From the fifth "There are new files" on, neither the folder nor the rule is in there, and the stand-in then does nothing. A real model might guess.
- **BUA Dive has the model write a note** about what was said before. The stand-in writes down every request, so this shows that the note is passed on, not that a real model writes a good one.

## What this can't tell

- One easy job, one voice, five sessions a case, one hour. A difference of one or two sessions can be chance.
- With the stand-in nothing is known about how good a model is with these agents.
- Freefall is made for the Mac. Its hands here are ours.
- The processor is slow, so more goes wrong before a correction is understood than on a fast computer.

`table.py` draws one table of all agents with all models, best first: `python table.py scores.json --models qwen4-35b-a3b holo4-35b gemma-4-31b`.
