"""Which models this server offers. Clients name one when they connect, and never see where it runs.

One model comes from the environment. For several, MODELS names a TOML file, or is the text of one, with a
table for each:

    [gemma-4-12b]
    engine = "vllm"                 # or vllm-inkling, llama.cpp
    url = "https://model.example.com"
    key = "GEMMA_KEY"               # the environment variable with the key, so that no key is in the file
    hears = true                    # it takes audio
    max_sessions = 4                # at once, on this model
    ears = ""                       # another table that takes audio, to write speech down for this one
    voice = ""                      # another table, of what says the answers aloud; see voice.py
    company = ""                    # who else gets the pictures and words, if it isn't you; clients are told
    session_header = ""             # a header that keeps a session on one of several model servers
    early = false                   # whether it keeps pictures and sound that are sent ahead; see early.py
    sleeps = false                  # whether its GPU stops while nobody uses it; then it is woken for each new connection
    ahead = false                   # whether it reads new pictures before an answer is wanted; see ahead.py
    reflexes = false                # whether what it said of a picture holds when that comes back; see reflex.py
    thoughts = 0                    # tokens that it may think before an answer; vLLM then needs a --reasoning-parser
"""

import os
import tomllib
from collections.abc import Mapping

from openpersist.server.early import Early
from openpersist.server.engine import ENGINES, ModelServer
from openpersist.server.voice import Voice
from openpersist.server.words import TinyWords, Words

SETTINGS = {"engine": str, "url": str, "key": str, "hears": bool, "max_sessions": int, "session_header": str}
SETTINGS |= {
    "ears": str,
    "voice": str,
    "company": str,
    "early": bool,
    "ahead": bool,
    "reflexes": bool,
    "sleeps": bool,
    "thoughts": int,
}
KINDS = ENGINES | {"sherpa-onnx": Words, "tinyasr": TinyWords, "sherpa-onnx-voice": Voice, "pokka": Voice}
NO = ("", "0", "false")


def load(
    env: Mapping[str, str] = os.environ, engines: Mapping[str, type[ModelServer]] = KINDS
) -> list[ModelServer]:
    """`engines` are the kinds of model servers there are. Raises ValueError if something is missing or misspelt."""
    if path := env.get("MODELS"):
        if "\n" in path:
            path, tables = "MODELS", tomllib.loads(path)
        else:
            with open(path, "rb") as file:
                tables = tomllib.load(file)
        if not tables:
            raise ValueError(f"{path} lists no models")
        servers = {name: _model(name, table, env, engines) for name, table in tables.items()}
        for name, table in tables.items():
            if ears := table.get("ears"):
                servers[name].ears = servers.get(ears)
                if not (servers[name].ears and (servers[ears].hears or not servers[ears].picked)):
                    raise ValueError(f"{name}: ears must name another table, of something that takes audio")
            if voice := table.get("voice"):
                servers[name].voice = servers.get(voice)
                if not isinstance(servers[name].voice, Voice):
                    raise ValueError(
                        f"{name}: voice must name another table, with the engine pokka or sherpa-onnx-voice"
                    )
        if not (models := [server for server in servers.values() if server.picked]):
            raise ValueError(f"{path} lists no models")
        return models
    if missing := [name for name in ("ENGINE_URL", "MODEL") if not env.get(name)]:
        raise ValueError(f"set {' and '.join(missing)}, or MODELS; docs/server.md says what they are")
    table = {
        "engine": env.get("ENGINE", "vllm"),
        "url": env["ENGINE_URL"],
        "key": "ENGINE_KEY",
        "hears": env.get("HEARS", "").lower() not in NO,
        "session_header": env.get("ENGINE_SESSION_HEADER", ""),
        "early": env.get("ENGINE_EARLY", "").lower() not in NO,
        "ahead": env.get("ENGINE_AHEAD", "").lower() not in NO,
        "reflexes": env.get("ENGINE_REFLEXES", "").lower() not in NO,
        "sleeps": env.get("ENGINE_SLEEPS", "").lower() not in NO,
    }
    return [_model(env["MODEL"], table, env, engines)]


def _model(name: str, table: dict, env: Mapping[str, str], engines: Mapping) -> ModelServer:
    if not isinstance(table, dict):
        raise ValueError(f"{name} must be a table, such as [{name}]")  # noqa: TRY004
    engine = table.get("engine", "vllm")
    if engine not in engines or (engines[engine].needs_url and not table.get("url")):
        raise ValueError(f"{name} needs a url, and an engine out of {', '.join(engines)}")
    own = engines[engine].settings
    for setting, value in table.items():
        if type(value) is not (SETTINGS | own).get(setting):
            raise ValueError(
                f"{name}: {setting} is not a setting of {engine}, or has the wrong type of value"
            )
    if engines[engine].elsewhere and "company" not in table:
        raise ValueError(f'{name} needs a company, so that clients know who gets their data; "" if it is you')
    key = env.get(table.get("key", ""), "")
    if table.get("key", "ENGINE_KEY") != "ENGINE_KEY" and not key:
        raise ValueError(f"{name}: the environment variable {table['key']} is not set")
    if table.get("ahead") and not engines[engine].keeps_prompts:
        raise ValueError(f"{name}: ahead needs llama.cpp or vLLM")
    more = {setting: table[setting] for setting in own if setting in table}
    if "model" in more:
        more["named"] = more.pop("model")
    server = engines[engine](table.get("url", ""), name, key, table.get("session_header", ""), **more)
    server.company = table.get("company", "")
    server.hears = table.get("hears", False)
    if table.get("early"):
        server.early = Early(server._http, server._headers)
    server.ahead = table.get("ahead", False)
    server.reflexes = table.get("reflexes", False)
    server.thoughts = table.get("thoughts", server.thoughts)
    server.sleeps = table.get("sleeps", False)
    server.max_sessions = table.get("max_sessions")
    return server
