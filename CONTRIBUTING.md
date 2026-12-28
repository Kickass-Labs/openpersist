# Contributing

Thank you for helping. These all count:

- Say what went wrong, or what you miss, in [an issue](https://github.com/Kickass-Labs/openpersist/issues/new/choose).
- Try a model, an agent or a graphics card that [the documentation](docs/README.md) doesn't name, and tell us how it went.
- Make a page in `docs` clearer.
- Fix something, or build something new.

Small fixes can come straight as a pull request. For anything larger, open an issue first and say what you want to do, so that you don't write something that doesn't fit.

Everyone here follows the [code of conduct](CODE_OF_CONDUCT.md).

## Report a problem

Look at [the list of known problems](docs/problems.md) first. Then open an issue with what you ran, what you expected and what happened instead. Say which system, graphics card and model you use. `model.log` in [openpersist's folder](docs/server.md) often says why a model didn't start. Remove keys and anything private before you paste it.

A security problem goes into [a private report](SECURITY.md), not into an issue.

## Change something

Fork the repository, and then, in a virtual environment with Python 3.11 or newer:

```
git clone https://github.com/YOUR-NAME/openpersist
cd openpersist
pip install -e '.[dev]'
playwright install chromium
npm ci --prefix tests/openai-js
pytest
ruff check . && ruff format --check .
```

The tests use a scripted model, so they need no graphics card. When you open a pull request, all of them run on Linux, and those that need no browser also on Windows and a Mac. [AGENTS.md](AGENTS.md#where-things-are) says where things are in the code.

- Add a test that fails without your change.
- If the change alters what someone sees or types, change the page in `docs` with it.
- openpersist connects apps to models. It has no tricks for a single agent or model, except in `engine.py`, `platforms.py` and `agents.py`, which exist for that.
- The connection follows OpenAI's Realtime format. What is ours is named as ours in [the protocol](docs/protocol.md).

You may use a coding agent. Read what it wrote before you send it, and run it.

By sending a change, you agree that it is under [the licence of this project](https://www.apache.org/licenses/LICENSE-2.0), Apache 2.0.
