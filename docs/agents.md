# Open source agents

Keep the agent you like, and let it run on an open model over a live connection. Most agents with a live mode speak OpenAI's Realtime format, and so does openpersist. So you change where the agent connects, and nothing else.

## What you need

Every setup below uses the same three values:

| | On your own computer | On a server somewhere else |
| --- | --- | --- |
| Address | `ws://127.0.0.1:8080` | `wss://live.example.com` |
| Model | what `openpersist up` printed, such as `gemma-4-12b` | one of those in `GET /v1/models` |
| Key | any text, such as `none` | your key |

Take a model that sees, hears and calls functions. All Gemma 4 models in [the list](models.md#which-one-to-take) do. The [quick start](start.md) shows how to get a server.

Answers come as text and actions, so an agent that would speak stays silent.

## All agents that connect

The live connection of each one was run against openpersist at the version given here, with typed and spoken requests, except the two marked as voice only. A newer version may have moved the setting.

| Agent | Tested version | How you set it up |
| --- | --- | --- |
| [Freefall](#freefall) | `9c4912d`, `88520b2` | Our adapter, or a setting |
| [StarDive](#stardive) | `ca1b0dd` | A setting |
| [DeskDive](#deskdive) | `0baa3fe` | A setting |
| [MiniSkydive](#miniskydive) | `71742ef` | A setting |
| [Opensky](#opensky-and-jiwa) | `20b21ac` | One line of code |
| [Jiwa](#opensky-and-jiwa) | `517a619` | One line of code |
| [Opendive, by elreco](#opendive) | `5ba041b` | One line of code |
| [Opendive, by BOT-HARI-01](#opendive) | `83a6d0b` | One line of code |
| [OpenSkyDrive](#openskydrive) | `f1d18ba` | One line of code |
| [openSkydive, by ThinkFlowLab](#openskydive) | `438f848` | Two lines of code, voice only |
| [Open Skydive, by Valen-Team](#open-skydive) | `52e78fe` | One line of code, voice only |

## Freefall

[Freefall](https://github.com/walidboulanouar/freefall) controls your Mac. There are two ways.

### With our adapter

This is the better way for a server somewhere else. Freefall gets openpersist as a provider of its own, picks a session up after a break, and its other OpenAI calls stay where they are.

```
git clone https://github.com/Kickass-Labs/openpersist
git clone https://github.com/walidboulanouar/freefall
cd freefall
git checkout 9c4912d
git am ../openpersist/evals/freefall/freefall-openpersist-adapter.patch
export FREEFALL_OPENPERSIST_BASE_URL=https://live.example.com/v1
export OPENPERSIST_KEY=your-key
```

Then choose the live provider `openpersist:gemma-4-12b`.

### With a setting

In `~/.config/freefall/config.toml`:

```toml
live_provider = "openai-realtime:gemma-4-12b"

[base_urls]
openai = "https://live.example.com/v1"
```

The key goes in `OPENAI_API_KEY`. This moves all of Freefall's OpenAI calls, also its default safety check, so choose another provider for that one.

For a server on your own computer, set `openai = "http://127.0.0.1:8080/v1"` and change two lines in `src/freefall/live/openai.py`, because Freefall expects an encrypted address:

```diff
-        return self.base_url.replace("https://", "wss://", 1) + ...
+        return self.base_url.replace("http", "ws", 1) + ...
-            ssl=ssl.create_default_context(cafile=certifi.where()),
+            ssl=ssl.create_default_context(cafile=certifi.where()) if url.startswith("wss") else None,
```

## StarDive

[StarDive](https://github.com/starixs/StarDive) has its connection from Freefall. Set it up in the same way, [with a setting](#with-a-setting), but in `~/.config/stardive/config.toml`.

## DeskDive

[DeskDive](https://github.com/lymvista/DeskDive) reads `~/.config/deskdive/deskdive.toml`:

```toml
[routing]
brain = "openpersist"
speech = "passthrough"

[providers.openpersist]
kind = "openai"
protocol = "openai-realtime"
endpoint = "ws://127.0.0.1:8080/v1"
model = "gemma-4-12b"
api_key_env = "OPENPERSIST_KEY"
```

`speech = "passthrough"` lets the model hear you directly. Set `OPENPERSIST_KEY` too: any text will do for a server without keys. Start it with `deskdive ui`.

## MiniSkydive

[MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) reads `config.toml`:

```toml
[llm]
dialect = "openai_realtime"
base_url = "ws://127.0.0.1:8080"
model = "gemma-4-12b"
```

The key goes in `SKYDIVE_API_TOKEN`. In its settings window, the same values are under OpenAI Realtime. It says that a few of its settings were ignored, which does no harm.

## Opensky and Jiwa

[Opensky](https://github.com/saadkamal/opensky) and [Jiwa](https://github.com/AryaBandhu/jiwa) are set up in the same way:

1. In `app/realtime.js`, change `wss://api.openai.com` to `ws://127.0.0.1:8080`, or to the address of your server.
2. Start it with `OPENSKY_MODEL=gemma-4-12b` in the environment.
3. In its setup, enter your key where it asks for the one from OpenAI, and turn on the live conversation.

## Opendive

Two projects have this name.

- [elreco/opendive](https://github.com/elreco/opendive): as [Opensky](#opensky-and-jiwa), but the model goes in `OPENDIVE_MODEL`.
- [BOT-HARI-01/opendive](https://github.com/BOT-HARI-01/opendive): change the same address in `src/live.ts`. The model goes in `OPENDIVE_OPENAI_REALTIME_MODEL`, and the key where it takes the one from OpenAI.

## OpenSkyDrive

[OpenSkyDrive](https://github.com/OpenSkyDrive/openskydrive): change the address in `ENDPOINT`, in `crates/osd-engine/src/realtime.rs`. Give the model with `start --model gemma-4-12b`, and the key in `OPENAI_API_KEY`.

## openSkydive

[openSkydive](https://github.com/ThinkFlowLab/openSkydive), by ThinkFlowLab, is voice only. In `bridge/openskydive_bridge/live_openai_realtime.py`, change the address in `URL` and the name in `MODEL`. Start it with `OPENSKYDIVE_LIVE_BACKEND=openai`, and the key in `OPENAI_API_KEY`.

## Open Skydive

[Open Skydive](https://github.com/Valen-Team/open-skydive), by Valen-Team, is voice only. Change the address in `OPENAI_REALTIME_ENDPOINT`, in `desktop/openai-realtime.mjs`. The model goes in `OPENAI_REALTIME_MODEL`. It checks that the key looks like one of OpenAI's, and that the address is OpenAI's or your own computer's. For a server somewhere else, also change `validateOpenAiRealtimeEndpoint` in the same file.

## Any other agent

An agent can connect if it has a live mode in OpenAI's Realtime format. Look in its code for `api.openai.com/v1/realtime`, `gpt-realtime` or `client.realtime.connect`. Then change three things:

1. **The address:** `wss://api.openai.com` becomes your server's.
2. **The model:** `gpt-realtime` becomes `gemma-4-12b`, or another that your server has.
3. **The key:** yours, or any text for a server without keys.

Or let your coding agent do it. Paste this into Claude Code or Codex, in the agent's folder:

```text
Make this agent use openpersist for its live connection. openpersist speaks OpenAI's Realtime format.
Read https://github.com/Kickass-Labs/openpersist/blob/main/docs/agents.md and docs/protocol.md there.
Change only the address, the model and the key. Show me what you will change before you change it.
```

Some agents can't connect this way:

| Why | Agents |
| --- | --- |
| They send screenshots over ordinary requests, and have no live connection | localdive, Wingsuit, airglide, Benson, Glide, Kalino, roomkit-oskv, NanoSkydive, OpenSkydive (nafisfaysal), Open Skydive (Steelman Labs), OpenSky (Abhishek764) |
| They only take models on the same computer, over ordinary requests | Skyfall |
| Their live connection has another format, or a fixed address | iCode Dive, Dive Makeup, Oxidive |
| They use OpenAI's own Skydive through a ChatGPT account | skyphone, Joyride |
| It runs a model of its own, and is not an app that connects | FlashCUA |

An agent of the first kind can still use openpersist if you give it a live mode. With our [Python client](python.md), that means one function that takes the screenshot, and one for each thing the agent can do.
