# openpersist

**Open source infrastructure for real-time agents.**

Video, audio and text stream in over one open connection. Text and calls to your own functions stream out. You pick the open model by name, and your agent stays the same when you pick another.

[![PyPI](https://img.shields.io/pypi/v/openpersist)](https://pypi.org/project/openpersist/)
[![Tests](https://github.com/Kickass-Labs/openpersist/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/Kickass-Labs/openpersist/actions/workflows/test.yml)
[![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](https://www.apache.org/licenses/LICENSE-2.0)

[Website](https://openpersist.dev) · [Quick start](#quick-start) · [Agents](#connect-your-agent) · [How it works](#how-it-works) · [Benchmarks](#benchmarks) · [Roadmap](#roadmap) · [Documentation](https://openpersist.dev/docs) · [Manifesto](MANIFESTO.md)

![A model works its way through a flight site: the connection is lost and comes back in the same session, it fills in the form, the cheapest flight sells out, and it takes the next one.](docs/computer-use.gif)

An open model on one graphics card, using a practice flight site in real time. The connection is cut, the session goes on, and when the cheapest flight sells out it takes the next one. [About this run](docs/benchmarks.md#using-a-computer)

## Why

Most agents that use a computer send a screenshot, wait for an answer, act, and start over. If the screen changes meanwhile, they find out late. If the connection drops, the work is often lost.

The ones that run live mostly depend on closed models. To do it with an open one, you first have to build the video, turn-taking, reconnects, session memory and model setup. openpersist is all of that, already built.

- **It stays connected.** The model keeps getting the newest screen, and looks again when something changes.
- **Sessions survive.** If a server or the connection breaks, the session goes on where it was. No call is lost, and none is carried out twice.
- **Any open model.** Gemma, Qwen, Ministral, Nemotron and [more](docs/models.md), in llama.cpp, vLLM, Ollama or LM Studio.
- **Easy to add.** It speaks OpenAI's Realtime format, so agents that are built for it connect with one command.
- **Yours to run.** On your own computer or a rented GPU. There is no account to make.

## Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), and a graphics card or a Mac with an Apple chip.

```
uv tool install openpersist
openpersist up
```

The first start downloads a model that suits your computer, 4 to 8 GB. Then [connect an agent](#connect-your-agent) or [build your own](#build-your-own).

No graphics card? Use a model that runs somewhere else: `openpersist up --at https://gpu.example.com`.

## Connect your agent

Leave `openpersist up` running, and run one command in the agent's folder:

| Agent | Runs on | Connect it | |
| --- | --- | --- | --- |
| [Freefall](https://github.com/walidboulanouar/freefall) | Windows, Mac | `openpersist connect freefall` | [Steps](docs/agents.md#freefall) |
| [TerpPilot](https://github.com/OnlyTerp/TerpPilot) | Windows | `openpersist connect terppilot` | [Steps](docs/agents.md#terppilot) |
| [Opensky](https://github.com/saadkamal/opensky) | Windows, Mac, Linux | `openpersist connect opensky` | [Steps](docs/agents.md#opensky) |
| [OpenUltron](https://github.com/codeWithNitish01/OpenUltron) | Windows | `openpersist connect openultron` | [Steps](docs/agents.md#openultron) |
| [Open Skydive, by Anil-matcha](https://github.com/Anil-matcha/open-skydive) | Mac | `openpersist connect anil-open-skydive` | [Steps](docs/agents.md#open-skydive-by-anil-matcha) |
| [StarDive](https://github.com/starixs/StarDive) | Mac | `openpersist connect stardive` | [Steps](docs/agents.md#stardive) |
| [DeskDive](https://github.com/lymvista/DeskDive) | Windows, Mac, Linux | `openpersist connect deskdive` | [Steps](docs/agents.md#deskdive) |
| [Dive Makeup](https://github.com/web-casa/divemakeup) | Windows, Mac, Linux | `openpersist connect divemakeup` | [Steps](docs/agents.md#dive-makeup) |
| [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) | Windows, Mac, Linux | `openpersist connect miniskydive` | [Steps](docs/agents.md#miniskydive) |
| [AnyDive](https://github.com/jd-opensource/AnyDive) | Windows, Mac, Linux | `openpersist connect anydive` | [Steps](docs/agents.md#anydive) |
| [Jiwa](https://github.com/AryaBandhu/jiwa) | Windows, Mac | `openpersist connect jiwa` | [Steps](docs/agents.md#jiwa) |
| [Opendive, by elreco](https://github.com/elreco/opendive) | Windows, Mac, Linux | `openpersist connect opendive` | [Steps](docs/agents.md#opendive-by-elreco) |
| [Opendive, by BOT-HARI-01](https://github.com/BOT-HARI-01/opendive) | Linux | `openpersist connect opendive` | [Steps](docs/agents.md#opendive-by-bot-hari-01) |
| [OpenSkyDrive](https://github.com/OpenSkyDrive/openskydrive) | Mac | `openpersist connect openskydrive` | [Steps](docs/agents.md#openskydrive) |
| [openSkydive, by ThinkFlowLab](https://github.com/ThinkFlowLab/openSkydive) | Windows, Mac, Linux | `openpersist connect openskydive` | [Steps](docs/agents.md#openskydive-by-thinkflowlab) |
| [Open Skydive, by Valen-Team](https://github.com/Valen-Team/open-skydive) | Windows, Mac, Linux | `openpersist connect openskydive` | [Steps](docs/agents.md#open-skydive-by-valen-team) |
| [Echo](https://github.com/deegolol/echo) | Windows | `openpersist connect echo` | [Steps](docs/agents.md#echo) |
| [SkydiveKit](https://github.com/weishuyue/SkydiveKit) | Mac | `openpersist connect skydivekit` | [Steps](docs/agents.md#skydivekit) |
| [Lingyu](https://github.com/zejazefugob456-ctrl/lingyu) | Windows, Mac | `openpersist connect lingyu` | [Steps](docs/agents.md#lingyu) |
| [Blueski](https://github.com/gvbytes/BlueSki) | Windows, Mac | `openpersist connect blueski` | [Steps](docs/agents.md#blueski) |
| [Benson](https://github.com/kenveroworks/benson) | Mac | `openpersist connect benson` | [Steps](docs/agents.md#benson) |
| [Wingsuit](https://github.com/loperdev/wingsuit) | Mac | `openpersist connect wingsuit` | [Steps](docs/agents.md#wingsuit) |
| [Open Voice Cursor](https://github.com/voice-cursor/open-voice-cursor) | Mac | `openpersist connect open-voice-cursor` | [Steps](docs/agents.md#open-voice-cursor) |
| [Airglide](https://github.com/castor639/airglide) | Mac | `openpersist connect airglide` | [Steps](docs/agents.md#airglide) |
| [Notchling](https://github.com/Souravdey777/notchling) | Mac | `openpersist connect notchling` | [Steps](docs/agents.md#notchling) |
| [open-skydive, by Steelman](https://github.com/Steelman-Labs/open-skydive) | Mac | `openpersist connect openskydive-steelman` | [Steps](docs/agents.md#open-skydive-by-steelman) |
| [OpenSkydive, by nafisfaysal](https://github.com/nafisfaysal/OpenSkydive) | Mac | `openpersist connect openskydive-nafis` | [Steps](docs/agents.md#openskydive-by-nafisfaysal) |
| [Glide](https://github.com/kendrekaran/glide) | Mac | `openpersist connect glide` | [Steps](docs/agents.md#glide) |
| [NanoSkydive](https://github.com/TianyuCodings/NanoSkydive) | Mac, Linux | `openpersist connect nanoskydive` | [Steps](docs/agents.md#nanoskydive) |
| [oma-use](https://github.com/itskaitou/oma-use) | Linux (Omarchy) | `openpersist connect oma-use` | [Steps](docs/agents.md#oma-use) |
| [opensky, by Abhishek764](https://github.com/Abhishek764/opensky) | Windows, Mac, Linux | `openpersist connect opensky-abhishek` | [Steps](docs/agents.md#opensky-by-abhishek764) |
| [Open Skydive, by Rikinshah787](https://github.com/Rikinshah787/open-skydive) | Mac, Linux | `openpersist connect openskydive-rikin` | [Steps](docs/agents.md#open-skydive-by-rikinshah787) |
| [OpenSkydive, by Nexting](https://github.com/Nexting-ai/open-skydive) | Mac | Its own settings | [Steps](docs/agents.md#openskydive-by-nexting) |
| [Airflow](https://github.com/galfrevn/airflow) | Mac | `openpersist connect airflow` | [Steps](docs/agents.md#airflow) |
| [TipTour](https://github.com/milind-soni/tiptour-macos) | Mac | `openpersist connect tiptour` | [Steps](docs/agents.md#tiptour) |
| [OsmoDive](https://github.com/shreyvaughn/osmodive) | Mac | `openpersist connect osmodive` | [Steps](docs/agents.md#osmodive) |
| [OpenSkydive, by UllrAI](https://github.com/UllrAI/OpenSkydive) | Mac | `openpersist connect openskydive-ullrai` | [Steps](docs/agents.md#openskydive-by-ullrai) |
| [Cloudglide](https://github.com/zqkra/cloudglide) | Mac | `openpersist connect cloudglide` | [Steps](docs/agents.md#cloudglide) |
| [Altitude](https://github.com/carbongotfound/altitude) | Mac | `openpersist connect altitude` | [Steps](docs/agents.md#altitude) |
| [Mindsurf](https://github.com/luizsdev/mindsurf) | Mac | `openpersist connect mindsurf` | [Steps](docs/agents.md#mindsurf) |
| [Kelpie](https://github.com/HenriGrimm/Kelpie) | Windows, Mac | `openpersist connect kelpie` | [Steps](docs/agents.md#kelpie) |
| [Bungee](https://github.com/sherwinvishesh/bungee) | Mac | `openpersist connect bungee` | [Steps](docs/agents.md#bungee) |
| [DSDiveX](https://github.com/FangKuaiAAA/DSDiveX) | Mac | `openpersist connect dsdivex` | [Steps](docs/agents.md#dsdivex) |
| [Pombagira](https://github.com/lorenzo-leuck/pombagira-computer-use) | Linux | `openpersist connect pombagira` | [Steps](docs/agents.md#pombagira) |
| [Line](https://github.com/iamsaipreetham/line) | Windows | `openpersist connect line` | [Steps](docs/agents.md#line) |
| [Parachute](https://github.com/andrewmlu/parachute) | Mac, Linux | `openpersist connect parachute` | [Steps](docs/agents.md#parachute) |
| [OpenDive, by sahilmahendrakar](https://github.com/sahilmahendrakar/opendive) | Mac | `openpersist connect opendive-sahil` | [Steps](docs/agents.md#opendive-by-sahilmahendrakar) |
| [QwenDive](https://github.com/SSS-Sunshine/QwenDive) | Windows | `openpersist connect qwendive` | [Steps](docs/agents.md#qwendive) |
| [Wingmode](https://github.com/fursonek/wingmode) | Windows | `openpersist connect wingmode` | [Steps](docs/agents.md#wingmode) |
| [ZeroDrag](https://github.com/GeekLuffy/ZeroDrag) | Windows, Linux | `openpersist connect zerodrag` | [Steps](docs/agents.md#zerodrag) |
| [Paraglide](https://github.com/priyanshusaini105/paraglide) | Linux, Windows, Mac | `openpersist connect paraglide` | [Steps](docs/agents.md#paraglide) |
| [Nanodive](https://github.com/Nanodiveapp/nanodive) | Mac | `openpersist connect nanodive` | [Steps](docs/agents.md#nanodive) |
| [Mikuda](https://github.com/ferdousmikdad/Mikuda) | Windows, Mac | `openpersist connect mikuda` | [Steps](docs/agents.md#mikuda) |
| [OpenDive, by sourabhsinha396](https://github.com/sourabhsinha396/opendive) | Windows, Mac | `openpersist connect opendive-sourabh` | [Steps](docs/agents.md#opendive-by-sourabhsinha396) |
| [Charlie](https://github.com/ItisPhoenix/Charlie) | Windows | `openpersist connect charlie` | [Steps](docs/agents.md#charlie) |
| [Hermes Talk](https://github.com/TheSmokeDev/hermes-talk) | Windows, Mac, Linux | Its own settings | [Steps](docs/agents.md#hermes-talk) |

**Built on a framework?** [Pipecat, LiveKit, Strands, LangChain and OpenAI's Agents SDK](docs/frameworks.md) work with a changed address.

**Another agent?** If it uses OpenAI's Realtime API, [change three settings](docs/agents.md#any-other-agent). If you want it in this list, [tell us](https://github.com/Kickass-Labs/openpersist/issues/new/choose) or send a pull request.

## Build your own

This agent watches your screen, listens to you and takes notes. Save it as `agent.py`, and start it with `uv run agent.py`:

```python
# /// script
# requires-python = ">=3.11"
# dependencies = ["openpersist"]
# ///
import asyncio

import openpersist


async def remember(note: str) -> str:
    """Writes down something that the user wants to remember."""
    with open("notes.txt", "a", encoding="utf-8") as file:
        file.write(note + "\n")
    return "written down"


async def main() -> None:
    async with openpersist.connect(
        instructions="You see the user's screen and hear the user. Answer in one short sentence.",
        tools=[remember],
    ) as live:
        live.watch(openpersist.screen)
        live.listen()
        print("Talk to it. Ctrl+C stops it.")
        async for event in live:
            if event["type"] == "response.output_text.done":
                print(event["text"])


try:
    asyncio.run(main())
except KeyboardInterrupt:
    pass
```

Give it other functions, and it does something else. There are more [examples](examples), and guides for [Python](docs/python.md) and [web pages](docs/web.md).

Or let Claude Code, Codex, Gemini, Grok Build or Hermes write it: [`openpersist skill`](docs/coding-agents.md) teaches them how.

## How it works

![Your app sends video, sound and text over one open connection. The model's words and function calls come back the same way.](docs/how-it-works.svg)

1. **Your agent streams what it sees and hears.** openpersist keeps the newest frame, and writes down what is said.
2. **The model gets only what matters now:** the job, what happened so far and the newest screen.
3. **Its answer streams back,** as words or a call to one of your functions.
4. **Your agent carries the call out,** and the model goes on from the new screen.
5. **Every step is saved,** so a break in between changes nothing.

[More about how it works](docs/how-it-works.md).

## Benchmarks

How soon a function call begins after a new picture and a request, with everything on one machine:

| Model | Hardware | A call begins | Right calls |
| --- | --- | --- | --- |
| Nemotron 3.5 Bolt E4B | RTX 4080 | 0.16 s | 20 of 20 |
| Gemma 4 12B | RTX 4080 | 0.2 s | 20 of 20 |
| Ministral 3 8B | RTX 4080 | 0.33 s | 20 of 20 |
| Nemotron 3.5 Super | RTX PRO 6000 | 0.48 s | 20 of 20 |
| Qwen4 35B A3B | L40S | 0.5 s | 20 of 20 |
| Gemma 4 31B | L40S | 0.61 s | 20 of 20 |
| Inkling 2 Mini | L40S | 0.9 s | 20 of 20 |
| Gemma 4 E4B | MacBook, M2 Pro | 1.18 s | 20 of 20 |
| Qwen3.8 27B | L40S | 1.24 s | 20 of 20 |

And the connection around the model:

| | |
| --- | --- |
| What openpersist itself adds to an answer | about 2 ms |
| An hour with 167 crashes and lost connections | 8,389 function calls, none lost and none doubled |
| The model sees a changed line on a 1 Mbit/s upload that loses 3% | after 0.12 s over WebRTC, 1.06 s over a WebSocket |
| Speech written down | 3.8% of the words wrong, ready as soon as the pause is noticed |
| First function call while someone still speaks, if you turn that on | 2.3 s before the last word, 22 of 24 right |

And with an agent: Freefall with Gemma 4 12B got 40 of 40 small tasks right with openpersist, and 20 alone. In a real app, JupyterLab, it was a tie, and Opensky did worse. [The whole comparison](docs/benchmarks.md#with-and-without-openpersist)

[All benchmarks](docs/benchmarks.md), and [how to run them yourself](docs/evals.md).

## Roadmap

It is early, and the connection may still change. Next:

- [ ] **A hosted version:** deploy your agent fast, without a GPU of your own
- [ ] **More agents:** a live mode for those that only send screenshots today
- [ ] **Eyes open during actions:** the model keeps watching while a slow function runs
- [ ] **Speech out:** the agent talks back
- [ ] **OpenAI's newer live protocol,** beside Realtime
- [ ] **Models made for live video,** which take in a stream and not single pictures
- [ ] **Version 1.0:** a connection that no longer changes

Something missing? [Say so in Discussions](https://github.com/Kickass-Labs/openpersist/discussions).

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) says how to start. The tests need no graphics card. If something doesn't work, see [how to fix a problem](docs/problems.md) or [open an issue](https://github.com/Kickass-Labs/openpersist/issues/new/choose). Report security problems [privately](SECURITY.md).

## Licence

Apache 2.0, see [LICENSE](LICENSE). The adapter in `evals/freefall` changes files of Freefall, which has [its own](evals/freefall/LICENSE).
