# Open source agents

One command connects an agent to an open model.

For Opensky, in its folder:

```
openpersist connect opensky
```

It prints how to start the agent.

## Before you connect

The [quick start](start.md) shows both parts.

1. Install openpersist: `uv tool install openpersist`
2. Leave `openpersist up` running in another window. For [a server somewhere else](server.md#put-it-on-the-internet), set `OPENPERSIST_SERVER` and `OPENPERSIST_KEY` instead.

## Choose your agent

| Agent | Runs on |
| --- | --- |
| [Freefall](#freefall) | Windows, Mac |
| [TerpPilot](#terppilot) | Windows |
| [OpenUltron](#openultron) | Windows |
| [Open Skydive, by Anil-matcha](#open-skydive-by-anil-matcha) | Mac |
| [StarDive](#stardive) | Mac |
| [DeskDive](#deskdive) | Windows, Mac, Linux |
| [Dive Makeup](#dive-makeup) | Windows, Mac, Linux |
| [MiniSkydive](#miniskydive) | Windows, Mac, Linux |
| [Opensky](#opensky) | Windows, Mac, Linux |
| [AnyDive](#anydive) | Windows, Mac, Linux |
| [Jiwa](#jiwa) | Windows, Mac |
| [Opendive, by elreco](#opendive-by-elreco) | Windows, Mac, Linux |
| [Opendive, by BOT-HARI-01](#opendive-by-bot-hari-01) | Linux |
| [OpenSkyDrive](#openskydrive) | Mac |
| [openSkydive, by ThinkFlowLab](#openskydive-by-thinkflowlab) | Windows, Mac, Linux |
| [Open Skydive, by Valen-Team](#open-skydive-by-valen-team) | Windows, Mac, Linux |
| [Echo](#echo) | Windows |
| [SkydiveKit](#skydivekit) | Mac |
| [Lingyu](#lingyu) | Windows, Mac |
| [Blueski](#blueski) | Windows, Mac |
| [Benson](#benson) | Mac |
| [Wingsuit](#wingsuit) | Mac |
| [Open Voice Cursor](#open-voice-cursor) | Mac |
| [Airglide](#airglide) | Mac |
| [Notchling](#notchling) | Mac |
| [open-skydive, by Steelman](#open-skydive-by-steelman) | Mac |
| [OpenSkydive, by nafisfaysal](#openskydive-by-nafisfaysal) | Mac |
| [Glide](#glide) | Mac |
| [NanoSkydive](#nanoskydive) | Mac, Linux |
| [opensky, by Abhishek764](#opensky-by-abhishek764) | Windows, Mac, Linux |
| [Hermes Talk](#hermes-talk) | Windows, Mac, Linux |

Building your own with Pipecat, LiveKit or OpenAI's Agents SDK? See [agent frameworks](frameworks.md).

Those that you start with `npm` need [Node.js](https://nodejs.org) 24. Answers come as text and actions, so an agent that would speak stays silent. TerpPilot, OpenUltron and Echo do speak, with voices of their own.

## Freefall

### On a Mac

With a server somewhere else, use the [app you download](https://github.com/walidboulanouar/freefall/releases):

```
openpersist connect freefall
```

1. Quit Freefall, and open it again.
2. Paste your key under Settings > Models > API keys > `OPENAI_API_KEY`.
3. Turn on Live.

With `openpersist up`, build it yourself, because the app only takes encrypted addresses:

```
git clone https://github.com/walidboulanouar/freefall
cd freefall
openpersist connect freefall
make app
open app/build/Freefall.app
```

The rest is the same, and any word will do as the key.

The app's live connection and its other OpenAI features share one address. So choose another company for its planner, or leave it off.

### On Windows

In PowerShell:

```
git clone https://github.com/walidboulanouar/freefall
cd freefall
openpersist connect freefall
```

It prints a line that starts Freefall with a request. Put your own request in it.

Agents that grew out of Freefall connect with the same command, in their folder.

## TerpPilot

In PowerShell:

```
git clone https://github.com/OnlyTerp/TerpPilot
cd TerpPilot
openpersist connect terppilot
.\install.cmd -Keep
.\start.cmd
```

If you have [TerpPilot](https://github.com/OnlyTerp/TerpPilot) already, only run `connect` and `start.cmd` in its folder.

Press Ctrl+Alt+K and type, or Ctrl+Alt+L and talk.

TerpPilot has no live connection of its own, so this adds one: a file, and a few lines in its `src/brain.py`. Your model decides what to do. TerpPilot still listens, speaks and asks before anything risky.

`update.cmd` can stop because of those lines. Then run `git stash`, update, and connect again. To go back, choose another model in its settings.

## OpenUltron

[Install OpenUltron](https://github.com/codeWithNitish01/OpenUltron#get-it). Then, in PowerShell, in its folder:

```
openpersist connect openultron
& '.\Start Ultron.cmd'
```

Say or type "Pilot mode", and what to do. Your model drives the computer. Questions outside Pilot mode still go to the AI that you chose in OpenUltron.

Pilot has no live connection of its own, so this adds one: a file, and a few lines in `src/ultron/server/pilot_mode.py`. An update can stop because of those lines. Then run `git stash`, update, and connect again.

## Open Skydive, by Anil-matcha

[Download it](https://github.com/Anil-matcha/open-skydive/releases), then:

```
openpersist connect anil-open-skydive
```

1. Quit Open Skydive, and open it again.
2. Paste your key under Settings > Models > API keys > `OPENAI_API_KEY`.
3. Turn on Live.

Its spoken replies can come from your Mac or from OpenAI. Choose your Mac, because the other one sends this key to OpenAI.

## StarDive

The app you download only talks to its maker's service, so build it yourself:

```
git clone https://github.com/starixs/StarDive
cd StarDive
openpersist connect stardive
make app-adhoc
make open
```

Choose to use your own API key, paste it as `OPENAI_API_KEY`, and start Live voice.

## DeskDive

[Install DeskDive](https://github.com/lymvista/DeskDive#readme), then:

```
openpersist connect deskdive
```

It prints the line that starts DeskDive.

## Dive Makeup

This needs [Go](https://go.dev/dl/) 1.27.

```
git clone https://github.com/web-casa/divemakeup
cd divemakeup
openpersist connect divemakeup
go build -o bin/ ./cmd/...
./bin/dive-launcher --lang en
```

Choose "Just show me", then OpenAI API as the platform, and paste your key. Your model circles things on your screen and explains them. "Do it for me" has no live connection: there it sends the key to OpenAI, so stay with "Just show me".

## MiniSkydive

[Download MiniSkydive](https://github.com/MiG-NJU/MiniSkydive/releases) and open it. This prints what to enter:

```
openpersist connect miniskydive
```

Enter it under Settings > API & Model > OpenAI Realtime, and choose Save & Apply.

## Opensky

```
git clone https://github.com/saadkamal/opensky
cd opensky
openpersist connect opensky
npm ci
```

Then run the line that `connect` printed. It starts Opensky with your key.

## AnyDive

```
git clone https://github.com/jd-opensource/AnyDive
cd AnyDive
openpersist connect anydive
cd anydive
npm ci
```

Then run the line that `connect` printed, and choose OpenAI API · Realtime in its settings.

## Jiwa

```
git clone https://github.com/AryaBandhu/jiwa
cd jiwa
openpersist connect jiwa
npm ci
```

Then run the line that `connect` printed. It starts Jiwa with your key.

## Opendive, by elreco

```
git clone https://github.com/elreco/opendive
cd opendive
openpersist connect opendive
npm ci
npm run driver
```

Then run the line that `connect` printed. It starts Opendive with your key.

## Opendive, by BOT-HARI-01

```
git clone https://github.com/BOT-HARI-01/opendive
cd opendive
openpersist connect opendive
npm install
```

Then run the line that `connect` printed. It starts Opendive with your key.

## OpenSkyDrive

It needs [Rust](https://rustup.rs).

```
git clone https://github.com/OpenSkyDrive/openskydrive
cd openskydrive
openpersist connect openskydrive
scripts/bundle.sh release
open target/OpenSkyDrive.app
```

Paste your key where it asks for one.

## openSkydive, by ThinkFlowLab

It uses openpersist to listen and talk with you. For the work on the screen it needs a model of its own. It also needs [uv](https://docs.astral.sh/uv/), [Rust](https://rustup.rs) and [Node.js](https://nodejs.org) 22.

```
git clone https://github.com/ThinkFlowLab/openSkydive
cd openSkydive
openpersist connect openskydive
scripts/start.sh
```

On Windows, the last line is `.\scripts\build-exe.ps1 -Install`. Then choose GPT Realtime under Settings > Voice, and paste your key.

## Open Skydive, by Valen-Team

You talk to it. It has no typed requests over the live connection.

```
git clone https://github.com/Valen-Team/open-skydive
cd open-skydive
openpersist connect openskydive
npm ci
npx install-electron
```

Then run the line that `connect` printed, and start the live voice with OpenAI Realtime.

## Echo

[Install Echo](https://github.com/deegolol/echo/releases). Then, in PowerShell:

```
cd $env:LOCALAPPDATA\Echo
openpersist connect echo
```

1. Quit Echo, and open it again.
2. Paste your key under API keys > OpenAI in its menu.

GPT-6 Luna in its menu is now your model. After an update of Echo, connect again.

## SkydiveKit

```
git clone https://github.com/weishuyue/SkydiveKit
cd SkydiveKit
openpersist connect skydivekit
cd desktop
npm ci
```

Then run the line that `connect` printed, and choose OpenAI API · Realtime in its settings.

## Lingyu

```
git clone https://github.com/zejazefugob456-ctrl/lingyu
cd lingyu
openpersist connect lingyu
npm install
```

Then run the line that `connect` printed, and choose GPT-4o Realtime in its settings.

## Blueski

It needs [Rust](https://rustup.rs), and on Windows also Python and the Visual Studio Build Tools with C++.

```
git clone https://github.com/gvbytes/BlueSki
cd BlueSki
openpersist connect blueski
./scripts/install.sh --install-applications --open
```

On Windows, the last line is `.\windows\build.ps1 -Install`.

Then choose OpenAI in its settings and put in your key. On Windows, choose it under Voice too. It answers in writing. Tasks that follow something in the camera picture need one of its other models.

## Benson

```
git clone https://github.com/kenveroworks/benson
cd benson
openpersist connect benson
./scripts/build_app.sh
open build/Benson.app
```

Then, in its settings, choose the provider Local or custom, and fill in the Base URL, Model ID and key that `connect` printed. This is the Mac app. Its Windows and Linux apps can't connect yet.

## Wingsuit

```
git clone https://github.com/loperdev/wingsuit
cd wingsuit
openpersist connect wingsuit
bin/build
open build/Wingsuit.app
```

It uses your model right away. For a server with keys, put yours into `~/.wingsuit.env`:

```
WINGSUIT_API_KEY=your key
```

## Open Voice Cursor

```
git clone https://github.com/voice-cursor/open-voice-cursor
cd open-voice-cursor
openpersist connect open-voice-cursor
CODESIGN_IDENTITY=- Scripts/try.sh
```

Then, in its settings, under Models, add another provider with the address and key that `connect` printed, and choose your model. This is for version 0.2 and later. Its voice model is a setting of its own.

## Airglide

```
git clone https://github.com/castor639/airglide
cd airglide
openpersist connect airglide
./build.sh
open dist/Airglide.app
```

Then add a model in its settings: OpenAI compatible, with the URL and model that `connect` printed, and your key. This is the Mac app.

## Notchling

```
git clone https://github.com/Souravdey777/notchling
cd notchling
openpersist connect notchling
npm ci
npm run package -- --install
```

For a server with keys, put yours into `~/.bob/.env`:

```
LOCAL_API_KEY=your key
```

## open-skydive, by Steelman

```
git clone --recurse-submodules https://github.com/Steelman-Labs/open-skydive.git
cd open-skydive
openpersist connect openskydive-steelman
uv sync
cp .env.example .env
```

Put the three lines that `connect` printed into `.env`, and start it:

```
uv run open-skydive
```

## OpenSkydive, by nafisfaysal

```
git clone https://github.com/nafisfaysal/OpenSkydive
cd OpenSkydive
openpersist connect openskydive-nafis
./scripts/build.sh
open dist/OpenSkydive.app
```

Then choose TrustedRouter in its settings, and paste your key. TrustedRouter is now your model.

## Glide

```
git clone https://github.com/kendrekaran/glide
cd glide
openpersist connect glide
scripts/build_app.sh
open build/Glide.app
```

Then, in its settings, choose Other OpenAI-compatible API, and fill in the base URL, model and key that `connect` printed.

## NanoSkydive

```
git clone https://github.com/TianyuCodings/NanoSkydive
cd NanoSkydive
openpersist connect nanoskydive
uv run nano.py --live "open the calculator and compute 12*7"
```

Without `--live` it only shows what it would do. For a server with keys, put yours into `.env`:

```
NANOSKYDIVE_API_KEY=your key
```

## opensky, by Abhishek764

```
git clone https://github.com/Abhishek764/opensky
cd opensky
openpersist connect opensky-abhishek
pip install -e .
opensky init --provider openpersist --base-url http://127.0.0.1:8080/v1 --model gemma-4-12b
opensky run "open the calculator"
```

`connect` prints the `init` line with your address and model. For a server with keys, set `OPENSKY_API_KEY` to yours. This is opensky in a terminal; its desktop app needs a build of your own.

## Hermes Talk

The voice plugin of [Hermes Agent](https://github.com/NousResearch/hermes-agent) has a setting for a server of your own. With [Hermes Talk](https://github.com/TheSmokeDev/hermes-talk#readme) installed and `openpersist up` running:

```
export TALK_PROVIDER=local
export TALK_LOCAL_URL=ws://127.0.0.1:8080/v1/realtime
export TALK_LOCAL_MODEL=gemma-4-12b
hermes talk
```

For a server somewhere else, use its `wss://` address, and put your key in `TALK_LOCAL_API_KEY`. Hermes hears you and works. Its answers come as text.

## Change or undo it

- **Another server or model:** run `openpersist connect` again. `--model NAME` takes another model than the server's first one that sees and hears.
- **Undo:** `git checkout` with the files that `connect` listed. If the agent had a settings file, the old one is beside it, with `.before-openpersist` at the end of its name.

It changes the address, the model and what checks the key. In Freefall, Echo, StarDive and Open Skydive by Anil-matcha, it also sets the agent's safety check to the agent's own offline one, because the other one asks an OpenAI model. With a server on your computer, Freefall and StarDive also go without their `check` tool, which can't look at the screen offline. The live model sees the screen itself. It never writes your key down.

## Any other agent

An agent can connect if it has a live mode in OpenAI's Realtime format. Look in its code for `api.openai.com/v1/realtime`, and change three things:

| | With `openpersist up` | With a server somewhere else |
| --- | --- | --- |
| Address, in place of `wss://api.openai.com` | `ws://127.0.0.1:8080` | `wss://live.example.com` |
| Model, in place of `gpt-realtime` | what it printed, such as `gemma-4-12b` | one of those in `GET /v1/models` |
| Key | any word | your key |

If it checks the key first, change `https://api.openai.com/v1/models` there too.

Or let your coding agent do it, in that agent's folder:

```prompt
Make this agent use openpersist for its live connection. openpersist speaks OpenAI's Realtime format.
Read https://github.com/Kickass-Labs/openpersist/blob/main/docs/agents.md and docs/protocol.md there.
Change only the address, the model and the key. Show me what you will change before you change it.
```

Many agents have no live connection, and send the whole conversation with every request. `connect` gives one to those above, such as Benson, Wingsuit and OpenUltron. For another agent, use [the same files](https://github.com/Kickass-Labs/openpersist/tree/main/src/openpersist/into): `chat.py` for Python (with `calls.py` for functions), `chat.mjs` for JavaScript and `OpenpersistChat.swift` for a Mac app. They take requests in OpenAI's chat completions format. Or, with our [Python client](python.md), write a live mode: one function that takes the screenshot, and one for each thing the agent can do.
