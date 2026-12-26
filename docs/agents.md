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
| [Freefall](#freefall) | Mac |
| [TerpPilot](#terppilot) | Windows |
| [Open Skydive, by Anil-matcha](#open-skydive-by-anil-matcha) | Mac |
| [StarDive](#stardive) | Mac |
| [DeskDive](#deskdive) | Windows, Mac, Linux |
| [MiniSkydive](#miniskydive) | Windows, Mac, Linux |
| [Opensky](#opensky) | Windows, Mac, Linux |
| [Jiwa](#jiwa) | Windows, Mac |
| [Opendive, by elreco](#opendive-by-elreco) | Windows, Mac, Linux |
| [Opendive, by BOT-HARI-01](#opendive-by-bot-hari-01) | Linux |
| [OpenSkyDrive](#openskydrive) | Mac |
| [openSkydive, by ThinkFlowLab](#openskydive-by-thinkflowlab) | Windows, Mac, Linux |
| [Open Skydive, by Valen-Team](#open-skydive-by-valen-team) | Windows, Mac, Linux |
| [Hermes Talk](#hermes-talk) | Windows, Mac, Linux |

Building your own with Pipecat, LiveKit or OpenAI's Agents SDK? See [agent frameworks](frameworks.md).

Those that you start with `npm` need [Node.js](https://nodejs.org) 24. Answers come as text and actions, so an agent that would speak stays silent. TerpPilot does speak, with a voice of its own.

## Freefall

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

The rest is the same, and any text will do as the key.

Its live connection and its other OpenAI features share one address. So choose another company for its planner, or leave it off.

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

It changes the address, the model and what checks the key. In Freefall, StarDive and Open Skydive by Anil-matcha, it also sets the agent's safety check to the agent's own offline one, because the other one asks an OpenAI model. With a server on your computer, Freefall and StarDive also go without their `check` tool, which can't look at the screen offline. The live model sees the screen itself. It never writes your key down.

## Any other agent

An agent can connect if it has a live mode in OpenAI's Realtime format. Look in its code for `api.openai.com/v1/realtime`, and change three things:

| | With `openpersist up` | With a server somewhere else |
| --- | --- | --- |
| Address, in place of `wss://api.openai.com` | `ws://127.0.0.1:8080` | `wss://live.example.com` |
| Model, in place of `gpt-realtime` | what it printed, such as `gemma-4-12b` | one of those in `GET /v1/models` |
| Key | any text | your key |

If it checks the key first, change `https://api.openai.com/v1/models` there too.

Or let your coding agent do it, in that agent's folder:

```prompt
Make this agent use openpersist for its live connection. openpersist speaks OpenAI's Realtime format.
Read https://github.com/Kickass-Labs/openpersist/blob/main/docs/agents.md and docs/protocol.md there.
Change only the address, the model and the key. Show me what you will change before you change it.
```

Agents that send screenshots over ordinary requests have no live connection to point here. Among them are localdive, Wingsuit, airglide, Glide, NanoSkydive and Skyfall. With our [Python client](python.md) you can give one a live mode: one function that takes the screenshot, and one for each thing the agent can do.
