# Other people's agents on OpenPersist

These runs answer one question: does an open source agent work when its model connection leads to us? Each agent's own live client is used, against our real session service. The model is a script, so the answers are always the same and no GPU or key is needed. The microphone is a real recording.

Every agent gets a typed request, calls its function, gets the result back and finishes. Then it hears "Press the export button" and does it again.

```
pip install -e '.[server,dev]' certifi httpx
python evals/agents/run.py ~/agents                # all of them
python evals/agents/run.py ~/agents freefall jiwa  # some of them
```

It needs `git`, `node` with `npm`, and `openssl`, and Rust for DeskDive and OpenSkyDrive, whose first build takes several minutes. The folder keeps the agents' code, and for each run `NAME.events` (everything that went over the connection) and `NAME.output`.

## These work

Run on 2026-12-24, all with typed and spoken requests except the two marked as voice only. `SERVER` is `ws://127.0.0.1:8080` for a server on the same computer, or `wss://` and the name of one elsewhere. The model has to be one that the server has, such as `gemma-4-12b`. The key is the server's; a server without keys takes any text.

| Agent | Version | How to point it at a server | Model and key |
| --- | --- | --- | --- |
| [Freefall](https://github.com/walidboulanouar/freefall) | 88520b2 | In `~/.config/freefall/config.toml`, under `[base_urls]`: `openai = "https://.../v1"`. For a server without TLS, two lines of code: see below | `live_provider = "openai-realtime:gemma-4-12b"`, `OPENAI_API_KEY` |
| [StarDive](https://github.com/starixs/StarDive) | ca1b0dd | As Freefall, from which it has this connection | As Freefall |
| [DeskDive](https://github.com/lymvista/DeskDive) | 0baa3fe | In `deskdive.toml`: see below | See below |
| [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) | 71742ef | In `config.toml`, under `[llm]`: `dialect = "openai_realtime"`, `base_url = "SERVER"` | `model` there, `SKYDIVE_API_TOKEN` |
| [Opensky](https://github.com/saadkamal/opensky) | 20b21ac | In `app/realtime.js`, `wss://api.openai.com` becomes `SERVER` | `OPENSKY_MODEL`, the OpenAI key in its setup |
| [Jiwa](https://github.com/AryaBandhu/jiwa) | 517a619 | The same line | `OPENSKY_MODEL`, the same |
| [Opendive](https://github.com/elreco/opendive) (elreco) | 5ba041b | The same line | `OPENDIVE_MODEL`, the same |
| [Opendive](https://github.com/BOT-HARI-01/opendive) (BOT-HARI-01) | 83a6d0b | The same address, in `src/live.ts` | `OPENDIVE_OPENAI_REALTIME_MODEL`, its OpenAI key |
| [OpenSkyDrive](https://github.com/OpenSkyDrive/openskydrive) | f1d18ba | `ENDPOINT` in `crates/osd-engine/src/realtime.rs` | `start --model`, `OPENAI_API_KEY` |
| [openSkydive](https://github.com/ThinkFlowLab/openSkydive) (ThinkFlowLab, voice only) | 438f848 | `URL` in `bridge/openskydive_bridge/live_openai_realtime.py`, with `OPENSKYDIVE_LIVE_BACKEND=openai` | `MODEL` in the same file, `OPENAI_API_KEY` |
| [Open Skydive](https://github.com/Valen-Team/open-skydive) (Valen-Team, voice only) | 52e78fe | `OPENAI_REALTIME_ENDPOINT` in `desktop/openai-realtime.mjs`. It takes only OpenAI or the same computer, so a server elsewhere also needs a change in `validateOpenAiRealtimeEndpoint` | `OPENAI_REALTIME_MODEL`; the key has to look like one of OpenAI's |

DeskDive:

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

Freefall for a server without TLS, in `src/freefall/live/openai.py` (`freefall-local` in the runs). The address is then `http://127.0.0.1:8080/v1`:

```diff
-        return self.base_url.replace("https://", "wss://", 1) + ...
+        return self.base_url.replace("http", "ws", 1) + ...
-            ssl=ssl.create_default_context(cafile=certifi.where()),
+            ssl=ssl.create_default_context(cafile=certifi.where()) if url.startswith("wss") else None,
```

`base_urls.openai` also moves Freefall's other OpenAI calls, such as its default safety check, so choose another provider for those. [Our adapter for Freefall](../freefall/README.md) avoids this and picks up a session after a break.

What was run is the part of each agent that talks to the model, with the changes above given to that part directly. Its window, its setup screens, its microphone and its hands on a real screen were not. MiniSkydive and OpenSkyDrive show a harmless notice that some of their settings are ignored. We answer in text, so an agent's voice stays silent. After a break these agents start a new session, as they do with OpenAI.

## These can't connect as they are

Found by reading their code, not by running them.

- They send screenshots over ordinary HTTP requests and have no live connection: localdive, Wingsuit, airglide, Benson, Glide, Kalino, roomkit-oskv, NanoSkydive, OpenSkydive (nafisfaysal), Open Skydive (Steelman Labs), OpenSky (Abhishek764).
- Skyfall accepts only models on the same computer, over HTTP.
- iCode Dive, Dive Makeup and Oxidive have a live connection, but in another provider's format or only to addresses they fix themselves.
- skyphone and Joyride use OpenAI's own Skydive through a ChatGPT account.
- FlashCUA serves its own model. It is another way to run one, not an app that connects.

## Adding an agent

Add it to `agents.py` with its version and the scripted answers in the form its functions expect, and write a driver in `drivers/` that uses the agent's own client. Don't copy the agent's code here: a driver only calls it. An agent that is changed in one file has that done by `run.py`, on the copy it fetched.
