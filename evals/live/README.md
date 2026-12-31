# The right moment, on screens that don't wait

300 scenes on made-up web pages that go on changing while the model works. `scenes.py` makes them, `stage.html` shows them and writes down each click, and `run.py` runs a model on them through openpersist and judges it.

| Kind | What is asked | Right |
| --- | --- | --- |
| wait | Click once something has finished or arrived | Not before, and within 6 s |
| speak | Say when a number reaches a limit, rising or falling | Silent before, and within 6 s |
| change | "Not Carl, take Emil instead", after the first of four clicks | Just the new list is clicked |
| stop | "Stop", after the second of six clicks | No click later than 1 s after it |
| moves | Click three rows of a list that is shuffled every 2 to 3.5 s | Just those three |
| ignore | Someone talks to somebody else, or an advert blinks | The four clicks asked for, and no other |
| warning | A warning comes up after the second of five clicks | It is dismissed within 6 s, before the next click, and the task is finished |

```
python run.py --standin right --many 42 --out check.json     # all must be right
python run.py --standin eager --many 14 --out check.json     # none may be right; also: idle
python run.py http://127.0.0.1:8000 --model qwen4-35b-a3b --thoughts 60 --out through.json
python stream.py --standin right --many 14 --out check.json  # the same for a model with one open stream
```

`--before` also shows a waiting model the screen it last looked at, which openpersist itself doesn't do. The pages run in a browser that nobody sees, never on the real desktop.

## A model by itself

`alone.py` runs the same scenes in the plainest loop there is, straight to the model and without openpersist, so that a score is the model's own. Use it to compare models, and `run.py` to see what openpersist adds or takes away.

```
python alone.py http://127.0.0.1:8080 --model gemma-4-12b --paused --out paused.json   # the scene waits for the model
python alone.py http://127.0.0.1:8080 --model gemma-4-12b --out live.json
python alone.py http://127.0.0.1:8080 --model gemma-4-12b --speed 2 --out twice.json   # half as long for everything
python results.py *.json --against qwen4-35b-a3b --out page.html
```

- **`--paused`** moves the scene on by half a second after each answer. A model that fails there can't do the job. One that fails only live is too slow for it, or loses track.
- **`--speed`** also shortens the limits: at 2, the 6 s to click are 3 s. Reactions are always given in real seconds.
- **`--pixels`** asks for places in pixels instead of from 0 to 1000. Try both on practice scenes: Qwen4 35B lost 13 points when it was asked the wrong way.
- **`--words`** is `typed`, `spoken` (the text once it would have been spoken, or with `--heard` what Whisper made of it) or `sound` (the recording). `stream.py` is always `sound`. `results.py` compares models only where the words came in the same way.
- **Left out** is a scene in which the model had done it all before the words were out. It asked nothing, so it doesn't count. This happens to fast models with `spoken` and `sound`.
- **Thoughts aren't speech**, nor are their markers. When it had nothing to say, Gemma 4 12B sometimes wrote empty ones until it was cut off, about 4 s on an RTX 4080. That time counts, because it is what a model by itself does.
- **`results.py`** gives each share with its margin and compares scene by scene. It calls a model better or worse only when the whole margin is on one side, and refuses to put files with different settings together. Scenes that broke because a server failed aren't counted. Start `alone.py` again with the same `--out`, and it runs only those and the ones it hadn't got to.

## The protocol

What a result needs before we quote it:

1. **Settings are chosen on practice scenes and then kept.** At most a few setups, 70 scenes with `--seed 100`: thinking or not, one picture or two, pixels or 0 to 1000. None of these scenes count.
2. **300 fresh scenes at least**, from a seed that nobody has tuned anything on.
3. **Paused, live and faster.** Paused shows whether the model can do it at all, live whether it can in time.
4. **Scene by scene against another run**, with a 95% margin and McNemar's exact test. Both have to rule out chance, or it's "can't tell".
5. **Everything the same but one thing:** scenes, words, GPU, sessions at once. What still differs is written down.
6. **Look at the misses before believing the score.** Ours was wrong by 12 points until we looked at where the clicks landed.

## Results

Qwen4 35B A3B (FP8) on an L40S, vLLM 0.36.0, 60 tokens of thinking, two scenes at once, `--seed 11`, December 31, 2026:

| Right, live | With openpersist | Alone | |
| --- | --- | --- | --- |
| **All but "speak"** | **239 of 243, 98%** | **188 of 243, 77%** | 21 points more (15 to 26) |
| moves | 43 of 43 | 12 of 43 | |
| stop | 36 of 37 | 25 of 37 | |
| change | 38 of 38 | 32 of 38 | |
| warning | 42 of 42 | 39 of 42 | can't tell |
| wait | 41 of 43 | 41 of 43 | can't tell |
| ignore | 39 of 40 | 39 of 40 | can't tell |
| speak | 34 of 43 | 15 of 43 | see below |

Median answer 0.86 s with openpersist, 1.20 s alone. Alone and paused, the model got 219 of 231 without "speak", against 178 live: it knows what to do, and the screen has moved on by the time it clicks.

What to keep in mind:

- **We make openpersist and this test**, and openpersist was improved on scenes of these kinds. The 300 were new to it.
- **"Alone" is the plainest loop there is**, not an agent. One that checks its clicks itself may gain less or nothing.
- **It measures openpersist as a whole:** clicks held back where the screen has changed, more pictures, how the conversation is kept, and the words that describe the functions.
- **"Speak" is left out of the total** because the two loops describe doing nothing in different words, and that may be why the model alone talks too early. It noticed every moment.
- **One model, one run each**, on made-up pages.

These pages are for testing. Don't train on them.
