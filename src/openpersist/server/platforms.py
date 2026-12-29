"""The programs that run models: which are on this computer, what their models can do, and whether one really works.

Each platform is asked in its own words, by one function below. What it says sorts out the models that can't be used.
Before one is used, `try_out` plays a short session with it, because only that shows that everything fits together.

A new platform needs a function here, and a class in engine.py if it doesn't take OpenAI's chat format as it is.
"""

import asyncio
import base64
import json
import os
import shutil
import struct
import zlib
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from openpersist.server.audio import wav
from openpersist.server.engine import (
    ENGINES,
    LOADING,
    AskAgain,
    EngineError,
    ModelServer,
    Starting,
    TooLong,
    Unavailable,
    http_to,
    is_here,
)

ANSWERS_IN = 5  # seconds that a platform has to say what it is


class Problem(Exception):
    """Something the person at the computer has to know, in words for them."""


@dataclass(frozen=True)
class Found:
    """A model that a platform offers. None means that the platform doesn't say."""

    name: str
    sees: bool | None = None
    calls: bool | None = None
    hears: bool | None = None
    size: float = 0  # GB
    context: int | None = None  # the tokens that it was started with, if that can't be changed from here
    company: str = ""  # who runs it, if it doesn't run here
    platform: str = ""
    url: str = ""
    engine: str = ""  # which of ENGINES asks it, if not the platform's usual one
    start_with: str = ""  # the options that vLLM needs for it
    path: str = ""  # where its server takes requests, if not at the usual place

    @property
    def lacks(self) -> str:
        """Why it can't be used, or nothing."""
        if self.company:
            return f"runs at {self.company}, and not on this computer"
        lacks = [
            what
            for what, able in (("take pictures", self.sees), ("call functions", self.calls))
            if able is False
        ]
        return f"can't {' or '.join(lacks)}" if lacks else ""

    @property
    def known(self) -> bool:
        return self.sees is not None and self.calls is not None


# What each platform says. None if the server is something else.


async def _get(http: httpx.AsyncClient, path: str, ask: dict | None = None) -> dict:
    """What a server answers, or nothing if it doesn't know the question. Raises httpx.HTTPError if it is away."""
    answer = await (http.post(path, json=ask) if ask else http.get(path))
    if answer.status_code in (401, 403):
        if "Authorization" in http.headers:
            raise Problem(f"{http.base_url} did not take the key in ENGINE_KEY.")
        raise Problem(f"{http.base_url} wants a key. Set ENGINE_KEY to it, and name the address with --at.")
    if answer.status_code in (502, 503, 504):  # what stands in front of a server that is still starting
        answer.raise_for_status()
    with suppress(ValueError):
        if answer.is_success and isinstance(said := answer.json(), dict):
            return said
    return {}


async def _llama_cpp(http: httpx.AsyncClient) -> list[Found] | None:
    about = await _get(http, "/props")
    if "build_info" not in about:
        return None
    senses, template = about.get("modalities", {}), about.get("chat_template_caps", {})
    models = (await _get(http, "/v1/models")).get("data", [])
    if len(models) != 1:  # it loads the one that is asked for, and what it said above is about none of them
        return [Found(model["id"]) for model in models]
    return [
        Found(
            Path(model["id"]).stem if model["id"].endswith(".gguf") else model["id"],
            sees=senses.get("vision"),
            calls=template.get("supports_tools"),
            hears=senses.get("audio"),
            context=about.get("default_generation_settings", {}).get("n_ctx"),
        )
        for model in models
    ]


async def _lm_studio(http: httpx.AsyncClient) -> list[Found] | None:
    if not (await _get(http, "/lmstudio-greeting")).get("lmstudio"):
        return None
    models = (await _get(http, "/api/v1/models")).get("models")
    if models is None:
        raise Problem("LM Studio is older than 0.4. Update it.")
    return [
        Found(
            model["key"],
            sees=model.get("capabilities", {}).get("vision"),
            calls=model.get("capabilities", {}).get("trained_for_tool_use"),
            hears=False,  # its server takes no sound, whatever the model can do
            size=model.get("size_bytes", 0) / 1e9,
        )
        for model in models
        if model["type"] == "llm"
    ]


async def _ollama(http: httpx.AsyncClient) -> list[Found] | None:
    if "version" not in await _get(http, "/api/version"):
        return None
    found = []
    for model in (await _get(http, "/api/tags")).get("models", []):
        can = model.get("capabilities")
        if can is None:  # older ones only say it for one model at a time
            can = (await _get(http, "/api/show", {"model": model["name"]})).get("capabilities")
        if can is None:
            found.append(Found(model["name"], size=model["size"] / 1e9))
        elif "completion" in can:
            found.append(
                Found(
                    model["name"],
                    sees="vision" in can,
                    calls="tools" in can,
                    hears="audio" in can,
                    size=model["size"] / 1e9,
                    company=urlsplit(model.get("remote_host") or "").hostname or "",
                )
            )
    return found


async def _vllm(http: httpx.AsyncClient) -> list[Found] | None:
    models = (await _get(http, "/v1/models")).get("data", [])
    # Its server written in Rust, which it needs for some models' pictures, says "vllm-frontend-rs".
    if not any(str(model.get("owned_by")).startswith("vllm") for model in models):
        return None
    found = []
    for model in models:
        # `root` is its place on Hugging Face, whatever name it was given.
        known_as = f"{model['id']} {model.get('root')}".lower()
        found.append(
            Found(
                model["id"],
                context=model.get("max_model_len"),
                engine="vllm-inkling" if "inkling-2" in known_as else "",  # it has to be asked in its own way
                start_with=next((flags for part, flags in VLLM_FLAGS.items() if part in known_as), ""),
            )
        )
    return found


def _parsers(calls: str, thoughts: str = "") -> str:
    return f"--tool-call-parser={calls}" + (f" --reasoning-parser={thoughts}" if thoughts else "")


# How vLLM finds the calls and thoughts in what a model writes, by a part of the model's name. From vLLM's
# documentation and the models' own pages, 2026-12-25. The first that fits is taken.
VLLM_FLAGS = {
    "inkling-2": _parsers("inkling"),
    "gemma-4": _parsers("gemma4"),
    "qwen4": _parsers("qwen4", "qwen4"),
    "agent-venus-35b": _parsers("qwen4", "qwen4"),
    "agent-venus-125b": _parsers("qwen3_coder", "qwen3"),
    "ui-venus-2": _parsers("qwen3_xml", "qwen3"),
    "qwen3.8": _parsers("qwen3_coder"),
    "qwen3.5": _parsers("qwen3_xml"),
    "qwen3-vl": _parsers("hermes"),
    "muse-glimmer": _parsers("muse_glimmer", "muse_glimmer"),
    "nemotron-3": _parsers("qwen3_coder", "nemotron_v3"),
    "deepseek-v4.1": _parsers("deepseek_v41", "deepseek_v41"),
    "kimi-k3": _parsers("kimi_k3", "kimi_k3"),
    "glm-5": _parsers("glm47", "glm47"),
    "glm-4.6v": _parsers("glm45", "glm45"),
    "hy4": _parsers("hy_v4", "hy_v4"),
    "minimax-m3": _parsers("minimax_m3", "minimax_m3"),
    "nemochonk": _parsers("mistral", "mistral") + " --tokenizer-mode=mistral",
    "ministral-3": _parsers("mistral"),
    "ling-3": _parsers("ling3", "ling3"),
    "holotron4": _parsers("qwen3_coder", "nemotron_v3"),
    "holo4": _parsers("qwen3_coder", "qwen3"),
    "lfm3": _parsers("qwen3_coder", "qwen3"),
    "minicpm-v": _parsers("qwen3_coder", "qwen3"),
    "step-3.7": _parsers("step3p5", "step3p5"),
    "step3-vl": _parsers("hermes", "deepseek_r1"),
}


async def _other(http: httpx.AsyncClient) -> list[Found] | None:
    models = (await _get(http, "/v1/models")).get("data")
    if not isinstance(models, list) or any("sent_to" in model for model in models):  # this is openpersist
        return None
    return [_described(model) for model in models]


def _described(model: dict) -> Found:
    """OpenRouter and some others say what a model takes. OpenAI's own format has only the name."""
    takes = model.get("architecture", {}).get("input_modalities")
    settings = model.get("supported_parameters")
    return Found(
        model["id"],
        sees=None if takes is None else "image" in takes,
        calls=None if settings is None else "tools" in settings,
        hears=False if takes is None else "audio" in takes,
    )


@dataclass(frozen=True)
class Platform:
    ask: Callable[[httpx.AsyncClient], Awaitable[list[Found] | None]]
    engine: str  # in engine.ENGINES
    port: int | None = None  # where it listens unless told otherwise
    program: str = ""  # which is there if it is installed
    start: str = ""  # how to start it
    get: str = "Give it one first"  # how it comes to a model


# The first one that knows a server is asked about it. llama.cpp also answers some of Ollama's questions.
PLATFORMS = {
    "llama.cpp": Platform(_llama_cpp, "llama.cpp", 8080),
    "LM Studio": Platform(
        _lm_studio,
        "lm-studio",
        1234,
        "~/.lmstudio/bin/lms",
        "Run `lms server start`, or turn on its server in the app",
        "Download one in its app",
    ),
    "Ollama": Platform(
        _ollama,
        "ollama",
        11434,
        "ollama",
        "Open its app, or run `ollama serve`",
        "Get one with `ollama pull gemma4:e4b`, for example",
    ),
    "vLLM": Platform(
        _vllm, "vllm", 8000, "vllm", "docs/server.md has the command that starts it with a model"
    ),
    "Another server": Platform(_other, "openai"),
}


# Looking for models


async def at(url: str, key: str = "") -> list[Found]:
    """The models of one server. Raises httpx.HTTPError if there is none, and ValueError if the address is no good."""
    given = url.rstrip("/").removesuffix("/chat/completions")
    url = given.removesuffix("/v1")
    async with http_to(url, key, timeout=ANSWERS_IN) as http:
        for name, platform in PLATFORMS.items():
            if (models := await platform.ask(http)) is not None:
                if not models:
                    raise Problem(f"{name} runs, but has no chat model yet. {platform.get}.")
                return [replace(model, platform=name, url=url) for model in models]
    if (
        given == url and urlsplit(url).path
    ):  # such as https://api.deepinfra.com/v1/openai, which has its own place
        async with http_to(url, key, timeout=ANSWERS_IN) as http:
            models = (await _get(http, "/models")).get("data")
        if isinstance(models, list):
            found = [_described(model) for model in models]
            return [replace(m, platform="Another server", url=url, path="/chat/completions") for m in found]
    return []


def addresses() -> list[str]:
    """Where the platforms listen on this computer."""
    ports = {platform.port for platform in PLATFORMS.values()} - {None}
    # Ollama's own setting, for those who moved it. Its server may be told to listen everywhere, as 0.0.0.0.
    moved = os.environ.get("OLLAMA_HOST", "")
    with suppress(ValueError):
        there = urlsplit(moved if "://" in moved else f"//{moved}")
        if there.port and there.hostname in (None, "localhost", "127.0.0.1", "0.0.0.0"):
            ports.add(there.port)
    return [f"http://127.0.0.1:{port}" for port in sorted(ports)]


async def here() -> tuple[list[Found], list[str]]:
    """All models on this computer that a running platform offers, and what to know about the other platforms."""
    places = addresses()
    asked = await asyncio.gather(*map(at, places), return_exceptions=True)
    found, notes = [], []
    for url, answer in zip(places, asked, strict=True):
        match answer:
            case list():
                found += answer
            case Problem():
                notes.append(str(answer))
            case httpx.HTTPStatusError():
                notes.append(f"The model server at {url} is still starting. Look again soon.")
            case httpx.HTTPError():
                pass  # nothing is there
            case _:  # it speaks HTTP, but isn't what we took it for
                notes.append(f"A server on this computer was not understood: {answer!r}")
    running = {model.platform for model in found}
    for name, platform in PLATFORMS.items():
        program = os.path.expanduser(platform.program)
        # Before Python 3.12, Windows only finds a program in a folder by its whole name.
        program = program and (shutil.which(program) or shutil.which(f"{program}.exe"))
        if program and name not in running and not any(name in note for note in notes):
            notes.append(f"{name} is installed, but offers no model now. {platform.start}.")
    return found, notes


def connect(model: Found, key: str = "") -> ModelServer:
    engine = ENGINES[model.engine or PLATFORMS[model.platform].engine](model.url, model.name, key)
    engine.hears, engine.context, engine.start_with = bool(model.hears), model.context, model.start_with
    if model.path:
        engine.path = model.path
    if not is_here(model.url):
        engine.company = urlsplit(model.url).hostname  # apps are told who gets the pictures and words
    return engine


# Trying one

REPORT = {
    "name": "report_colors",
    "description": "Reports the colors of the newest picture.",
    "parameters": {
        "type": "object",
        "properties": {
            side: {"type": "string", "enum": ["red", "green", "blue", "yellow"]} for side in ("left", "right")
        },
        "required": ["left", "right"],
    },
}
COLORS = {"red": (220, 30, 30), "green": (30, 160, 60), "blue": (30, 60, 220), "yellow": (250, 220, 30)}


async def try_out(engine: ModelServer, hears: bool | None = False) -> None:
    """Plays the middle of a session: a picture, a call and its result, and then another picture to act on.

    Raises Problem if the model can't do that, and Starting if it isn't there yet.
    If nobody knows whether it hears, that is tried too.
    """
    first, then = {"left": "blue", "right": "green"}, {"left": "yellow", "right": "red"}
    call = {"name": REPORT["name"], "arguments": json.dumps(first)}
    messages = [
        {"role": "system", "content": "You watch a picture. Report its colors each time it changes."},
        {"role": "user", "content": [_picture(**first), {"type": "text", "text": "Report the colors."}]},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call00001", "type": "function", "function": call}],
        },
        {"role": "tool", "tool_call_id": "call00001", "content": "done"},
        {
            "role": "user",
            "content": [
                _picture(**then),
                {"type": "text", "text": "It has changed. Report the colors again."},
            ],
        },
    ]
    calls, usual, manner = [], engine.silence, engine.manner
    with_what = (
        f"Start it with {engine.start_with}." if engine.start_with else "docs/server.md says with which."
    )
    engine.silence = LOADING  # some load the model only now
    try:
        await engine.prepare()
        async for part in engine.stream(messages, [REPORT]):
            if isinstance(part, list):
                calls = part
        if hears is None:
            engine.hears = await _takes_sound(engine)
    except Starting:
        raise
    except AskAgain:  # in another way now, of which there are only a few
        return await try_out(engine, hears)
    except TooLong as e:
        if engine.manner != manner:
            return await try_out(engine, hears)
        raise Problem("It did not come to an end, perhaps because it always thinks first.") from e
    except EngineError as e:
        if "--enable-auto-tool-choice" in str(
            e
        ):  # what vLLM says, and the most likely thing to be missing there
            raise Problem(
                "vLLM was started without --enable-auto-tool-choice and --tool-call-parser, so the model can't call"
                f" functions. {with_what}"
            ) from e
        raise Problem(f"It gave an error: {e}") from e
    finally:
        engine.silence = usual
    if engine.manner != manner:  # it thought first, so perhaps the next way keeps it from that
        return await try_out(engine, hears)
    if engine.shows_thoughts:
        raise Problem(
            f"Its thoughts come as if they were the answer, without a --reasoning-parser. {with_what}"
        )
    if not calls:
        raise Problem("It answered in words where it should have called a function.")
    try:
        said = json.loads(calls[0]["arguments"])
    except ValueError:
        said = calls[0]["arguments"]
    if calls[0]["name"] != REPORT["name"] or said != then:
        raise Problem(
            f"It should have called {REPORT['name']} with {then}, but called {calls[0]['name']} with {said}."
        )


async def _takes_sound(engine: ModelServer) -> bool:
    sound = base64.b64encode(wav(bytes(16_000), 16_000)).decode()  # half a second of silence
    try:
        await engine.write_down([{"type": "input_audio", "input_audio": {"data": sound, "format": "wav"}}])
    except Unavailable:
        raise
    except EngineError:
        return False
    return True


def _picture(left: str, right: str) -> dict:
    """A PNG with a color on each side."""
    width, height = 448, 224
    row = b"\0" + bytes(COLORS[left]) * (width // 2) + bytes(COLORS[right]) * (width // 2)
    parts = (
        (b"IHDR", struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0)),
        (b"IDAT", zlib.compress(row * height)),
        (b"IEND", b""),
    )
    png = b"\x89PNG\r\n\x1a\n" + b"".join(
        struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        for kind, data in parts
    )
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()},
    }
