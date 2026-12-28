# Other people's agents on openpersist

These runs answer one question: does an open source agent work when its model connection leads to us? Each agent is connected with `openpersist connect`, as in [the guide](../../docs/agents.md), or with its own setting, and then its own live client is used against our real session service. The model is a script, so the answers are always the same and no GPU or key is needed. The microphone is a real recording.

Every agent gets a typed request, calls its function, gets the result back and finishes. Then it hears "Press the export button" and does it again.

```
pip install -e '.[dev]' certifi
python evals/agents/run.py ~/agents                # all of them
python evals/agents/run.py ~/agents freefall jiwa  # some of them
```

It needs `git`, `node` with `npm`, and `openssl`, Rust for DeskDive and OpenSkyDrive, whose first build takes several minutes, Go for Dive Makeup, and Swift for six Mac apps ([`swift.py`](drivers/swift.py) says how). The folder keeps the agents' code, and for each run `NAME.events` (everything that went over the connection) and `NAME.output`.

## These work

Run on 2026-12-25, TerpPilot on 2026-12-26, OpenUltron, Dive Makeup, AnyDive, Echo, SkydiveKit, Lingyu and the ten above Hermes Talk on 2026-12-28, all with typed and spoken requests except those marked otherwise. What `connect` changes in each is in [`agents.py`](../../src/openpersist/agents.py) of the package.

| Agent | Version |
| --- | --- |
| [Freefall](https://github.com/walidboulanouar/freefall) | 88520b2 |
| [TerpPilot](https://github.com/OnlyTerp/TerpPilot) (written requests: it writes down speech itself) | e9d1969 |
| [OpenUltron](https://github.com/codeWithNitish01/OpenUltron) (its Pilot; written requests: it writes down speech itself) | a2412a8 |
| [Open Skydive](https://github.com/Anil-matcha/open-skydive) (Anil-matcha) | c8b7d2a |
| [StarDive](https://github.com/starixs/StarDive) | 38c2df8 |
| [DeskDive](https://github.com/lymvista/DeskDive) | 0baa3fe |
| [Dive Makeup](https://github.com/web-casa/divemakeup) (its guide, which marks things on the screen) | 49a84cd |
| [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) | 71742ef |
| [Opensky](https://github.com/saadkamal/opensky) | 20b21ac |
| [AnyDive](https://github.com/jd-opensource/AnyDive) | a28feb8 |
| [Jiwa](https://github.com/AryaBandhu/jiwa) | 517a619 |
| [Opendive](https://github.com/elreco/opendive) (elreco) | 5ba041b |
| [Opendive](https://github.com/BOT-HARI-01/opendive) (BOT-HARI-01) | 83a6d0b |
| [OpenSkyDrive](https://github.com/OpenSkyDrive/openskydrive) | f1d18ba |
| [openSkydive](https://github.com/ThinkFlowLab/openSkydive) (ThinkFlowLab, voice only) | fdd52e9 |
| [Open Skydive](https://github.com/Valen-Team/open-skydive) (Valen-Team, voice only) | 6d3e44b |
| [Echo](https://github.com/deegolol/echo) (written requests: it writes down speech itself) | 7b57c7d |
| [SkydiveKit](https://github.com/weishuyue/SkydiveKit) | 996fee4 |
| [Lingyu](https://github.com/zejazefugob456-ctrl/lingyu) | 18ae998 |
| [Blueski](https://github.com/gvbytes/BlueSki) (Mac, and Windows as `blueski-windows`) | 6a4fa4f |
| [Benson](https://github.com/kenveroworks/benson) (written requests) | be447fe |
| [Wingsuit](https://github.com/loperdev/wingsuit) (written requests) | df6657e |
| [Open Voice Cursor](https://github.com/voice-cursor/open-voice-cursor) (written requests) | fc9fa72 |
| [Airglide](https://github.com/castor639/airglide) (written requests) | bcf369a |
| [Notchling](https://github.com/Souravdey777/notchling) (written requests) | 94881c9 |
| [open-skydive](https://github.com/Steelman-Labs/open-skydive) (Steelman, written requests) | b7ad4c9 |
| [OpenSkydive](https://github.com/nafisfaysal/OpenSkydive) (nafisfaysal, written requests) | cbc92f4 |
| [Glide](https://github.com/kendrekaran/glide) (written requests) | c319bca |
| [NanoSkydive](https://github.com/TianyuCodings/NanoSkydive) (written requests, on its own practice screen) | 2b945f0 |
| [opensky](https://github.com/Abhishek764/opensky) (Abhishek764, written requests) | 75002a0 |
| [Hermes Talk](https://github.com/TheSmokeDev/hermes-talk), over its setting for a server of your own | 6772e9b |

And these [frameworks](../../docs/frameworks.md), each with a small agent that has one function:

| Framework | Version |
| --- | --- |
| OpenAI Agents SDK for Python | 0.30.0 |
| OpenAI Agents SDK for JavaScript | 0.25.0 |
| Pipecat | 1.19.0 |
| LiveKit Agents, without a room | 1.9.7 |
| Strands Agents | 1.71.0 |
| LangChain's [react-voice-agent](https://github.com/langchain-ai/react-voice-agent) | da2fd6b |

[Our adapter for Freefall](../freefall/README.md) is another way in, which also picks up a session after a break.

What was run is the part of each agent that talks to the model. Its window, its setup screens, its microphone and its hands on a real screen were not: what the guide says about those comes from reading its code. We answer in text, so an agent's voice stays silent. After a break these agents start a new session, as they do with OpenAI.

TerpPilot is the exception to most of this, because its connection is ours: [`terppilot.py`](../../src/openpersist/into/terppilot.py), which `connect` puts into it. It goes on in the same session after a break, and speaks with its own voice. It was run on Linux, where TerpPilot's parts for Windows are empty.

OpenUltron, Echo and the typed requests of Freefall also use a connection of ours: [`chat.py`](../../src/openpersist/into/chat.py) and [`freefall.py`](../../src/openpersist/into/freefall.py). Their own code makes the request and reads the answer. OpenUltron was run on Linux, with its tools answered by a script.

Blueski's live connections for Mac and Windows were run on Linux, as `connect` left them, over WebSockets, which is how its Mac app now talks too. The whole apps were not built. Its Windows app speaks over WebRTC when it can. Only the page of its Mac app was tried that way, in Chromium.

Benson, Wingsuit, Open Voice Cursor, Airglide, Glide and OpenSkydive (nafisfaysal) are Mac apps with [`OpenpersistChat.swift`](../../src/openpersist/into/OpenpersistChat.swift), and Notchling has [`chat.mjs`](../../src/openpersist/into/chat.mjs). The files with which they ask their model were run on Linux, as `connect` left them. The whole apps were not built then. On 2026-12-28 Benson and Wingsuit were built on a Mac, with Gemma 4 E4B behind them: they answered simple typed requests and opened Calculator.

NanoSkydive, opensky (Abhishek764) and open-skydive (Steelman) are in Python and also use `chat.py`. opensky gets [`calls.py`](../../src/openpersist/into/calls.py) for its functions.

TerpPilot was also run whole on Windows, with Gemma 4 12B on an RTX 4080 and TerpPilot's own test of 48 jobs, twice, on 2026-12-26. Right with openpersist: 40 and 40. With the same model asked directly: 40 and 39, which is a tie. The median job took as long (2.2 s), and so did the card. Where both gave the same answers, the next one began about 0.04 s later with openpersist, because it has the question read in a request of its own first. The same eight jobs failed both ways, and they are the model's mistakes: in one it obeyed an instruction planted in a table. No job sent a picture, and its voice was off.

## These can't connect as they are

Found by reading their code, not by running them.

- They send screenshots over ordinary HTTP requests and have no live connection: localdive, Kalino, roomkit-oskv, NanoSkydive, Open Skydive (Steelman Labs), OpenSky (Abhishek764).
- Skyfall accepts only models on the same computer, over HTTP.
- iCode Dive and Oxidive have a live connection, but in another provider's format or only to addresses they fix themselves.
- skyphone and Joyride use OpenAI's own Skydive through a ChatGPT account.
- FlashCUA serves its own model. It is another way to run one, not an app that connects.

## Adding an agent

A framework is one line with `framework` in `agents.py` here, with fixed versions, and a small agent in `drivers/`.

For anything else, add it to `src/openpersist/agents.py` with what has to change in it, and to `agents.py` here with its version and the scripted answers in the form its functions expect, and write a driver in `drivers/` that uses the agent's own client. Don't copy the agent's code here: a driver only calls it.
