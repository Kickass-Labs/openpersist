# openpersist

Live sessions between an app and an open model: video, sound and text go in, text and function calls come out.

**Building something with openpersist?** Read [skills/openpersist/SKILL.md](skills/openpersist/SKILL.md) instead. The rest of this file is for changing openpersist itself.

## Commands

```bash
pip install -e '.[dev]' && playwright install chromium
pytest                                   # a scripted model, so no graphics card is needed
pytest tests/test_client.py -k proxy     # some of them
ruff check . && ruff format --check .
```

`tests/test_openai.py` also needs `npm ci --prefix tests/openai-js`.

## Where things are

| | |
| --- | --- |
| `src/openpersist/client/` | The Python client: `session.py` stays connected, `tools.py` turns functions into tools |
| `src/openpersist/server/conversation.py` | A session on the server: when the model answers, and what it is shown |
| `src/openpersist/server/engine.py`, `platforms.py` | The only code that knows about vLLM, llama.cpp, Ollama and LM Studio |
| `src/openpersist/server/local.py` | `openpersist up` |
| `src/openpersist/agents.py` | `openpersist connect` |
| `web/openpersist.js` | The client for web pages |
| `docs/`, `skills/` | The documentation and the skill. Both go into the package |

## Rules

- The connection follows OpenAI's Realtime format. What is ours is named as ours in `docs/protocol.md`.
- Tell the model facts about its session, never what to do. That is up to the app.
- `openpersist connect` changes where an agent's requests go, never its instructions.
- No tricks for a single agent or model, except in `engine.py`, `platforms.py` and `agents.py`.
- Add a test that fails without your change.
- If a change alters what someone sees or types, change its page in `docs/` too, and `skills/openpersist/SKILL.md` if it says so there.
- A new page in `docs/` has to be listed in `docs/README.md`.
- A new version goes to PyPI when its tag is pushed in the public repository: `v0.1.0` for version 0.1.0 in `pyproject.toml`.
- Keys never go into code, logs or commits.
