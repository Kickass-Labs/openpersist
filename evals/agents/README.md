# Other people's agents on openpersist

These runs answer one question: does an open source agent work when its model connection leads to us? Each agent is connected with `openpersist connect`, as in [the guide](../../docs/agents.md), or with its own setting, and then its own live client is used against our real session service. The model is a script, so the answers are always the same and no GPU or key is needed. The microphone is a real recording.

Every agent gets a typed request, calls its function, gets the result back and finishes. Then it hears "Press the export button" and does it again.

```
pip install -e '.[dev]' certifi
python evals/agents/run.py ~/agents                # all of them
python evals/agents/run.py ~/agents freefall jiwa  # some of them
```

It needs `git`, `node` with `npm`, and `openssl`, and Rust for DeskDive and OpenSkyDrive, whose first build takes several minutes. The folder keeps the agents' code, and for each run `NAME.events` (everything that went over the connection) and `NAME.output`.

## These work

Run on 2026-12-25, all with typed and spoken requests except the two marked as voice only. What `connect` changes in each is in [`agents.py`](../../src/openpersist/agents.py) of the package.

| Agent | Version |
| --- | --- |
| [Freefall](https://github.com/walidboulanouar/freefall) | 88520b2 |
| [Open Skydive](https://github.com/Anil-matcha/open-skydive) (Anil-matcha) | c8b7d2a |
| [StarDive](https://github.com/starixs/StarDive) | 38c2df8 |
| [DeskDive](https://github.com/lymvista/DeskDive) | 0baa3fe |
| [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) | 71742ef |
| [Opensky](https://github.com/saadkamal/opensky) | 20b21ac |
| [Jiwa](https://github.com/AryaBandhu/jiwa) | 517a619 |
| [Opendive](https://github.com/elreco/opendive) (elreco) | 5ba041b |
| [Opendive](https://github.com/BOT-HARI-01/opendive) (BOT-HARI-01) | 83a6d0b |
| [OpenSkyDrive](https://github.com/OpenSkyDrive/openskydrive) | f1d18ba |
| [openSkydive](https://github.com/ThinkFlowLab/openSkydive) (ThinkFlowLab, voice only) | fdd52e9 |
| [Open Skydive](https://github.com/Valen-Team/open-skydive) (Valen-Team, voice only) | 6d3e44b |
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

## These can't connect as they are

Found by reading their code, not by running them.

- They send screenshots over ordinary HTTP requests and have no live connection: localdive, Wingsuit, airglide, Benson, Glide, Kalino, roomkit-oskv, NanoSkydive, OpenSkydive (nafisfaysal), Open Skydive (Steelman Labs), OpenSky (Abhishek764).
- Skyfall accepts only models on the same computer, over HTTP.
- iCode Dive, Dive Makeup and Oxidive have a live connection, but in another provider's format or only to addresses they fix themselves.
- skyphone and Joyride use OpenAI's own Skydive through a ChatGPT account.
- FlashCUA serves its own model. It is another way to run one, not an app that connects.

## Adding an agent

A framework is one line with `framework` in `agents.py` here, with fixed versions, and a small agent in `drivers/`.

For anything else, add it to `src/openpersist/agents.py` with what has to change in it, and to `agents.py` here with its version and the scripted answers in the form its functions expect, and write a driver in `drivers/` that uses the agent's own client. Don't copy the agent's code here: a driver only calls it.
