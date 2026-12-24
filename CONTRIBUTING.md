# Contributing

Thank you for helping. Small fixes can come straight as a pull request. For anything larger, open an issue first and say what you want to do, so that you don't write something that doesn't fit.

## Report a problem

Look at [the list of known problems](docs/problems.md) first. Then open an issue with what you ran, what you expected and what happened instead. Say which system, graphics card and model you use. `model.log` in [openpersist's folder](docs/server.md) often says why a model didn't start. Remove keys and anything private before you paste it.

## Change something

```
git clone https://github.com/Kickass-Labs/openpersist
cd openpersist
pip install -e '.[dev]'
playwright install chromium
pytest
ruff check . && ruff format --check .
```

The tests use a scripted model, so they need no graphics card. The same tests run on Linux, Windows and a Mac when you open a pull request.

- Add a test that fails without your change.
- If the change alters what someone sees or types, change the page in `docs` with it.
- openpersist connects apps to models. It has no tricks for a single agent or model, except in `engine.py`, `platforms.py` and `agents.py`, which exist for that.
- The connection follows OpenAI's Realtime format. What is ours is named as ours in [the protocol](docs/protocol.md).

By sending a change, you agree that it is under [the licence of this project](LICENSE), Apache 2.0.
