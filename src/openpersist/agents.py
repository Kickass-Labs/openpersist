"""`openpersist connect AGENT`: makes an open source agent use openpersist for its live connection.

Each agent keeps the address of its model somewhere else: in its settings, or in its code. This knows where, for the
agents that evals/agents tests. It asks the server which models it has first, so a wrong address or key shows up here
and not in the agent. It never writes down a key.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from openpersist.client.session import HERE, LOCAL

ADDRESS = r"wss?://[^/\"'`?]+"
SITE = r"https?://[^/\"'`?]+"


class Problem(Exception):
    """Something the person has to know, in words for them."""


@dataclass(frozen=True)
class Server:
    ws: str  # such as wss://live.example.com
    model: str
    key: bool = True  # whether the agent has to send one

    @property
    def http(self) -> str:
        return self.ws.replace("ws", "http", 1)

    @property
    def here(self) -> bool:
        return urlsplit(self.ws).hostname in LOCAL

    def fill(self, text: str | bool | int) -> str | bool | int:
        if not isinstance(text, str):
            return text
        for name, value in (("WS", self.ws), ("HTTP", self.http), ("MODEL", self.model)):
            text = text.replace(f"<{name}>", value)
        return text


@dataclass(frozen=True)
class Change:
    """One place in an agent's code. `old` also matches what `new` makes, so that connecting again works."""

    file: str  # <PACKAGE> stands for the folder of an agent that grew out of Freefall
    old: str  # a regular expression that is there exactly once
    new: str
    unless: str = ""  # what the file has in it when the agent already does this itself
    optional: bool = False  # the agent connects without it too


@dataclass(frozen=True)
class Agent:
    name: str  # as in the command
    title: str
    repository: str
    changes: tuple[Change, ...] = ()
    here_only: tuple[Change, ...] = ()  # changes that only a server without encryption needs
    offline: tuple[
        tuple[str, str, str], ...
    ] = ()  # settings that turn on its own safety check, if its owner says yes
    offline_here: tuple[Change, ...] = ()  # what goes with that on a server without encryption
    adds: tuple[tuple[str, str], ...] = ()  # files of ours from `into`, and where they go in its folder
    settings: str = ""  # its settings file, in the home folder
    settings_here: bool = False  # or in its own
    values: tuple[tuple[str, str, str | bool | int], ...] = ()  # table, setting, value
    unset: tuple[tuple[str, str, str], ...] = ()  # the same, unless they picked another company for it
    fresh: tuple[tuple[str, str, str], ...] = ()  # the same, only for someone who has not set it up yet
    app: str = ""  # its name for `defaults`, on a Mac
    defaults: tuple[tuple[str, str], ...] = ()  # what its app does not read from a file
    start: str = ""  # run with the key in OPENAI_API_KEY
    env: tuple[tuple[str, str], ...] = ()  # what else it is started with
    build: tuple[str, ...] = ()  # commands in its folder, after connecting
    terminal: str = ""  # how it is started where there is no app of it, which is anywhere but on a Mac
    download: bool = False  # its ready-made app can be connected too, if the server has encryption
    then: str = ""  # what is left to do in the agent


# Opensky, and what grew out of it. The model is written into the address, because their settings know only OpenAI's.
def opensky(folder: str) -> Change:
    return Change(
        f"{folder}/realtime.js",
        rf'"{ADDRESS}/v1/realtime\?model=" \+ encodeURIComponent\([^()]+\)',
        '"<WS>/v1/realtime?model=" + encodeURIComponent("<MODEL>")',
    )


OPENSKY = opensky("app")


# Where a Mac app makes the session for its requests. Those that go to us take the live connection from then on.
def session(file: str, delegate: str, name: str = "configuration", before: str = "") -> Change:
    ours, to = f"OpenpersistChat.into({name})", re.escape(delegate)
    return Change(
        file,
        rf"{before}URLSession\(configuration: ({re.escape(ours)}|{name}), delegate: {to},",
        f"{before}URLSession(configuration: {ours}, delegate: {delegate},",
    )


# What ours needs besides the packages of an agent in Python. `after` is one of those.
# What both of oma-use's requests begin with, with ours before it the second time
_OMA_USE = (
    r"(        if self\.base_url == .*\n(            .*\n|\r?\n(?=            ))+)?"
    r"        scheme, host, port, path = self\._parse_url\(self\.base_url\)\r?\n"
)


def lines_after(file: str, after: str, *lines: str) -> Change:
    found = "".join(rf"\r?\n{re.escape(line)}" for line in lines)
    return Change(file, rf"(?<=\n){re.escape(after)}({found})?(?=\r?\n)", "\n".join((after, *lines)))


def takes_live(file: str, after: str = "import httpx") -> Change:
    """For an agent that asks with httpx: what transport.py has for it."""
    return lines_after(file, after, "from .openpersist_http import live")


def http_adds(folder: str) -> tuple[tuple[str, str], ...]:
    return (
        ("chat.py", f"{folder}/openpersist_chat.py"),
        ("calls.py", f"{folder}/openpersist.py"),
        ("transport.py", f"{folder}/openpersist_http.py"),
    )


BYTES = 'bytes = "1"'
BODY = 'http-body = "1"'
RUSTLS = 'rustls = { version = "0.23", default-features = false, features = ["ring", "std", "tls12"] }'
CHARLIE = "app/src-tauri/src/brain/"


def tungstenite(version: str, tls: str = "rustls-tls-native-roots") -> str:
    return f'tungstenite = {{ version = "{version}", default-features = false, features = ["handshake", "{tls}"] }}'


def asks_live(file: str, before: str, request: str, after: str) -> Change:
    """For an agent that asks with reqwest: what reqwest.rs has in the place of `send`."""
    ours = f"crate::openpersist::send({request})"
    old = "|".join(re.escape(sent) for sent in (f"{request}.send()", ours))
    return Change(file, f"{re.escape(before)}({old}){re.escape(after)}", f"{before}{ours}{after}")


def rust_adds(folder: str, client: str = "reqwest.rs", tls: str = "rustls.rs") -> tuple[tuple[str, str], ...]:
    return (
        ("chat.rs", f"{folder}/openpersist_chat.rs"),
        (client, f"{folder}/openpersist.rs"),
        (tls, f"{folder}/openpersist_tls.rs"),
    )


def needs(after: str, *packages: str) -> Change:
    more = "".join(f', "{package}"' for package in packages)
    return Change("pyproject.toml", rf'"{re.escape(after)}"({re.escape(more)})?,', f'"{after}"{more},')


AGAIN = "If you used it before, choose OpenAI's Realtime connection in its settings."
# They ask here if a key is good before they take it.
OPENSKY_KEY = Change(
    "app/connections.js",
    rf'openai: \(model\) => \["{SITE}/v1/models"?[^\]]*\]',
    'openai: (model) => ["<HTTP>/v1/models"]',
)
NPM = ("npm ci",)
# Freefall and the many agents that grew out of it. Their Python package has another name in each.
FREEFALL = (
    Change(
        "<PACKAGE>/live/openai.py",
        r'self\.base_url\.replace\("http(s://", "wss://|", "ws)", 1\)',
        'self.base_url.replace("http", "ws", 1)',
        unless="_validated_ws_url(self.base_url",
    ),
    Change(
        "<PACKAGE>/live/openai.py",
        r'ssl=ssl\.create_default_context\(cafile=certifi\.where\(\)\)( if self\.base_url\.startswith\("https"\) else None)?,',
        'ssl=ssl.create_default_context(cafile=certifi.where()) if self.base_url.startswith("https") else None,',
        unless='if url.startswith("wss://") else None',
    ),
)
# Freefall's `check` has a second model look at the screen. With the offline decider it says yes to every question, so whoever
# picks that one goes without `check`. The model that they use here sees the screen itself.
OFFLINE = (("", "decider", "local"),)
WITHOUT_CHECK = (
    Change(
        "<PACKAGE>/live/openai.py",
        r'"instructions": (system|"\\n"\.join\(.*\)),(?=\r?\n)',
        '"instructions": "\\n".join(s for s in system.split("\\n") if not s.startswith("- check(")),',
    ),
    Change(
        "<PACKAGE>/live/openai.py",
        r'for t in tools( if t\.name != "check")?(?=\r?\n)',
        'for t in tools if t.name != "check"',
    ),
)
# For what is typed in a terminal, they open a connection for every step. These keep one.
FREEFALL_ADDS = (
    ("chat.py", "<PACKAGE>/providers/openpersist_chat.py"),
    ("freefall.py", "<PACKAGE>/providers/openai_realtime.py"),
)
PLANNER = ("", "provider", "openai-realtime:<MODEL>")
# Live asks a second model where something is on the screen. Without this, that is one of Google's, and it gets the picture.
FINDER = ("", "grounder", "openai-realtime:<MODEL>")
LIVE = (("liveProvider", "openai-realtime:<MODEL>"),)
FREEFALL_SETTINGS = (
    ("", "live_provider", "openai-realtime:<MODEL>"),
    ("base_urls", "openai", "<HTTP>/v1"),
)

AGENTS = (
    Agent(
        "freefall",
        "Freefall",
        "walidboulanouar/freefall",
        here_only=FREEFALL,
        offline=OFFLINE,
        offline_here=WITHOUT_CHECK,
        adds=FREEFALL_ADDS,
        settings=".config/freefall/config.toml",
        values=(*FREEFALL_SETTINGS, PLANNER),
        unset=(FINDER,),
        app="ai.freefall.app",
        defaults=LIVE,
        build=("make app", "open app/build/Freefall.app"),
        terminal='uv run freefall run --live --text "Open the calculator"',
        download=True,
        then="Quit Freefall if it is open, and open it again. Paste your key under Settings > Models > API keys > OPENAI_API_KEY, and turn on Live.",
    ),
    Agent(
        "stardive",
        "StarDive",
        "starixs/StarDive",
        here_only=FREEFALL,
        offline=OFFLINE,
        offline_here=WITHOUT_CHECK,
        settings=".config/stardive/config.toml",
        values=FREEFALL_SETTINGS,
        app="com.starixs.StarDive",
        defaults=LIVE,
        build=("make app-adhoc", "make open"),
        then="Paste your key as OPENAI_API_KEY in its settings for models, and start Live voice.",
    ),
    Agent(
        "anil-open-skydive",
        "Open Skydive",
        "Anil-matcha/open-skydive",
        offline=OFFLINE,
        settings=".config/openskydive/config.toml",
        values=FREEFALL_SETTINGS,
        app="ai.openskydive.app",
        defaults=LIVE,
        then="Quit Open Skydive if it is open, and open it again. Paste your key under Settings > Models > API keys > "
        "OPENAI_API_KEY, and turn on Live.",
    ),
    Agent(
        "terppilot",
        "TerpPilot",
        "OnlyTerp/TerpPilot",
        # It has no live connection of its own, so it gets one: a brain beside the four that it has.
        (
            Change(
                "src/brain.py",
                r'(    if m\.get\("address"\) and [^\n]*"openpersist"[^\n]*\n(        .*\n)+)?'
                r'    plans = use == "local" and ',
                """    if m.get("address") and m["address"] == (m.get("extra") or {}).get("openpersist"):
        from openpersist_brain import LiveBrain
        rules = small.rules(system, m) if "⟦" in system else system
        return LiveBrain(m["model"], rules, m["address"], m["effort"], m.get("context"), m["sees"])
    plans = use == "local" and """,
            ),
        ),
        adds=(("terppilot.py", "src/openpersist_brain.py"),),
        settings="data/setup.toml",
        settings_here=True,
        values=(
            ("brain", "use", "local"),
            ("brain", "maker", "openai"),  # what it had before may be Claude's
            ("brain", "address", "<HTTP>/v1"),
            ("brain", "model", "<MODEL>"),
            ("brain", "sees", True),
            # What `openpersist up` gives a model is less than TerpPilot counts on. With this it begins anew in time.
            ("brain", "context", 12_000),
            ("brain", "rules", "short"),
            ("brain.extra", "openpersist", "<HTTP>/v1"),  # so that another address is not taken for ours
        ),
        fresh=(("voice", "use", "local"),),  # else it asks for a ChatGPT plan
        then="Close TerpPilot if it is open, and start it with start.cmd from this window. After update.cmd, run this again.",
    ),
    Agent(
        "openultron",
        "OpenUltron",
        "codeWithNitish01/OpenUltron",
        # Its Pilot has no live connection either. Its own ways of asking stay below ours.
        (
            Change(
                "src/ultron/server/pilot_mode.py",
                r"(    from ultron\.server import openpersist_chat\r?\n(    .*\r?\n)+?    return\r?\n\r?\n)?"
                r"    url, headers, model = b\._endpoint\(b\.BRAIN_MODEL\)",
                """    from ultron.server import openpersist_chat
    key = os.environ.get("OPENPERSIST_KEY", "")
    yield from openpersist_chat.stream(messages, "<HTTP>/v1", "<MODEL>", key, 400)
    return

    url, headers, model = b._endpoint(b.BRAIN_MODEL)""",
            ),
        ),
        adds=(("chat.py", "src/ultron/server/openpersist_chat.py"),),
        then="Close OpenUltron if it is open, start it from this window with & '.\\Start Ultron.cmd', and turn on Pilot.",
    ),
    Agent(
        "echo",
        "Echo",
        "deegolol/echo",
        # Its menu has three models by name. "GPT-6 Luna" becomes ours, or the menu would put another one back.
        (
            Change(
                "bridge/bridge.py",
                r'(?<=")luna": "[^"]+"',
                'luna": "openai-realtime:<MODEL>"',
            ),
        ),
        adds=FREEFALL_ADDS,
        settings=".config/freefall/config.toml",
        offline=OFFLINE,
        values=(PLANNER, ("base_urls", "openai", "<HTTP>/v1")),
        fresh=(  # what it writes by itself when there is no file
            ("", "confirmations", True),
            ("", "max_tokens", 4000),
            ("", "grounder", "minicpm:http://127.0.0.1:8081/v1"),
            ("", "live_provider", "local:owl"),
            ("", "operator", "owl:http://127.0.0.1:8081/v1"),
        ),
        then="Quit Echo if it is open, and open it again. Paste your key under API keys > OpenAI in its menu, where "
        "GPT-6 Luna now means <MODEL>. After an update of Echo, run this again.",
    ),
    # The next ones ask a model with a request for every step. `into` has the live connection that they get.
    Agent(
        "wingsuit",
        "Wingsuit",
        "loperdev/wingsuit",
        (
            Change(
                "Sources/LLM.swift",
                r"(URLSession\.shared|OpenpersistChat\.session)\.data\(for: r\)",
                "OpenpersistChat.session.data(for: r)",
            ),
        ),
        adds=(("OpenpersistChat.swift", "Sources/OpenpersistChat.swift"),),
        app="ai.fyltre.wingsuit",
        defaults=(
            ("provider", "custom"),
            ("baseURL", "<HTTP>/v1"),
            ("fastModel", "<MODEL>"),
            ("strongModel", "<MODEL>"),
        ),
        build=("bin/build", "open build/Wingsuit.app"),
        then="Put your key into ~/.wingsuit.env as WINGSUIT_API_KEY=...",
    ),
    Agent(
        "open-voice-cursor",
        "Open Voice Cursor",
        "voice-cursor/open-voice-cursor",
        (session("Sources/Providers/Transport/HTTP.swift", "RedirectBlocker()"),),
        adds=(("OpenpersistChat.swift", "Sources/Providers/Transport/OpenpersistChat.swift"),),
        build=("CODESIGN_IDENTITY=- Scripts/try.sh",),
        then="In its settings, under Models, add another provider: <HTTP>/v1 and your key. Then choose <MODEL>.",
    ),
    Agent(
        "airglide",
        "Airglide",
        "castor639/airglide",
        (
            Change(
                "Sources/Airglide/Client.swift",
                r"static let network = URLSession\(configuration: (\.ephemeral|OpenpersistChat\.into\(\.ephemeral\)),",
                "static let network = URLSession(configuration: OpenpersistChat.into(.ephemeral),",
            ),
        ),
        adds=(("OpenpersistChat.swift", "Sources/Airglide/OpenpersistChat.swift"),),
        build=("./build.sh", "open dist/Airglide.app"),
        then="In its settings, add a model: OpenAI compatible, <HTTP>/v1/chat/completions, <MODEL> and your key.",
    ),
    Agent(
        "benson",
        "Benson",
        "kenveroworks/benson",
        (
            session("Sources/Jarvis/Brain/LLMTypes.swift", "sharedDelegate", "cfg"),
            session("Sources/Jarvis/Brain/LLMTypes.swift", "self", "cfg"),
        ),
        adds=(("OpenpersistChat.swift", "Sources/Jarvis/Brain/OpenpersistChat.swift"),),
        build=("./scripts/build_app.sh", "open build/Benson.app"),
        then="In its settings, choose the provider Local or custom, with <HTTP>/v1 as the Base URL, <MODEL> as the "
        "Model ID, and your key.",
    ),
    Agent(
        "glide",
        "Glide",
        "kendrekaran/glide",
        (session("Sources/GlideCore/HTTPModelSession.swift", "HTTPRedirectGuard.shared"),),
        adds=(("OpenpersistChat.swift", "Sources/GlideCore/OpenpersistChat.swift"),),
        build=("scripts/build_app.sh", "open build/Glide.app"),
        then="In its settings, choose Other OpenAI-compatible API, with <HTTP>/v1 as the base URL, <MODEL> as the "
        "model, and your key.",
    ),
    Agent(
        "openskydive-nafis",
        "OpenSkydive",
        "nafisfaysal/OpenSkydive",
        (
            Change(
                "Sources/OpenSkydive/Planning.swift",
                rf': "{SITE}/v1/chat/completions"',
                ': "<HTTP>/v1/chat/completions"',
            ),
            session("Sources/OpenSkydive/Planning.swift", "Network()", "config"),
        ),
        adds=(("OpenpersistChat.swift", "Sources/OpenSkydive/OpenpersistChat.swift"),),
        build=("./scripts/build.sh", "open dist/OpenSkydive.app"),
        then="In its settings, choose TrustedRouter, which now means <MODEL>, and paste your key.",
    ),
    Agent(
        "osmodive",
        "OsmoDive",
        "shreyvaughn/osmodive",
        (session("Sources/DiveCore/ServerSession.swift", "NoRedirects()", before="        net = "),),
        adds=(("OpenpersistChat.swift", "Sources/DiveCore/OpenpersistChat.swift"),),
        build=("Support/install",),
        then="On its AI Model page, choose API key, with <HTTP>/v1 as the Address, <MODEL> as the Model, and your key.",
    ),
    Agent(
        "openskydive-ullrai",
        "OpenSkydive",
        "UllrAI/OpenSkydive",
        (
            Change(
                "Sources/OpenSkydive/OpenRouter.swift",
                rf'"{SITE}/(api/)?v1/chat/completions"',
                '"<HTTP>/v1/chat/completions"',
            ),
            session("Sources/OpenSkydive/OpenRouter.swift", "NoRedirect()", "config"),
        ),
        adds=(("OpenpersistChat.swift", "Sources/OpenSkydive/OpenpersistChat.swift"),),
        build=("Scripts/package-app.sh", "open Build/OpenSkydive.app"),
        then="Paste your key in its settings. Every model there now means <MODEL>.",
    ),
    Agent(
        "cloudglide",
        "Cloudglide",
        "zqkra/cloudglide",
        (
            session("Sources/CloudglideProviders/DirectAPIProviders.swift", "NoRedirectDelegate()", "config"),
            *(
                Change(
                    "Sources/CloudglideProviders/STTProviders.swift",
                    rf'URL\(string: "{SITE}/v1"\)!(?=,\s+apiKey: [^\n]+\n\s+model: {model})',
                    'URL(string: "<HTTP>/v1")!',
                )
                for model in ("resolvedModel", "env")
            ),
        ),
        adds=(("OpenpersistChat.swift", "Sources/CloudglideProviders/OpenpersistChat.swift"),),
        build=("./scripts/build-app.sh release", "open dist/Cloudglide.app"),
        then="In Settings, Agent, choose the OpenAI API and paste your key. Every model there now means <MODEL>.",
    ),
    Agent(
        "altitude",
        "Altitude",
        "carbongotfound/altitude",
        (
            Change(
                "Sources/AltitudeCore/Providers.swift",
                r"(URLSession\.shared|OpenpersistChat\.session)\.bytes\(for: request\)",
                "OpenpersistChat.session.bytes(for: request)",
            ),
        ),
        adds=(("OpenpersistChat.swift", "Sources/AltitudeCore/OpenpersistChat.swift"),),
        build=("scripts/build-app.sh",),
        then="In its settings, choose OpenAI as the provider, with <HTTP>/v1 as the Base URL, <MODEL> as the Model, and "
        "your key.",
    ),
    Agent(
        "mindsurf",
        "Mindsurf",
        "luizsdev/mindsurf",
        (
            session("Sources/Jarvis/Brain/LLMTypes.swift", "sharedDelegate", "cfg"),
            session("Sources/Jarvis/Brain/LLMTypes.swift", "self", "cfg"),
        ),
        adds=(("OpenpersistChat.swift", "Sources/Jarvis/Brain/OpenpersistChat.swift"),),
        build=(
            'MINDSURF_OUTPUT_DIR="$PWD/build/mine" MINDSURF_SIGN_IDENTITY=- ./scripts/build_app.sh',
            "open build/mine/Mindsurf.app",
        ),
        then="In its settings, turn on Use Local / Custom Endpoint, with <HTTP>/v1 as the Base URL, <MODEL> as the Model "
        "ID, and your key.",
    ),
    # These three have a live connection of their own, with OpenAI's address in the code.
    Agent(
        "openskydive-rikin",
        "Open Skydive",
        "Rikinshah787/open-skydive",
        (
            Change(
                "src/realtime/openai.rs",
                rf'const URL: &str = "{ADDRESS}/v1/realtime";',
                'const URL: &str = "<WS>/v1/realtime";',
            ),
            Change(
                "src/realtime/openai.rs",
                r'DEFAULT_MODEL: &str = "[^"]+";',
                'DEFAULT_MODEL: &str = "<MODEL>";',
            ),
        ),
        build=("cargo run --release",),
        then="In Settings > Live, turn on Talk live, choose OpenAI Realtime, leave the model empty and paste your key. "
        "Then click the microphone.",
    ),
    Agent(
        "airflow",
        "Airflow",
        "galfrevn/airflow",
        (
            Change(
                "runtime/realtime/openai.py",
                rf'ENDPOINT_URL = "{ADDRESS}/v1/realtime"',
                'ENDPOINT_URL = "<WS>/v1/realtime"',
            ),
            Change("data/realtimeopenai.yaml", r"(?m)^model: [^\r\n]+", 'model: "<MODEL>"'),
            # It only knows answers that are spoken.
            Change(
                "runtime/realtime/openaiwire.py",
                r'TRANSCRIPT = \((\r?\n    "response\.output_text\.delta",)?',
                'TRANSCRIPT = (\n    "response.output_text.delta",',
            ),
        ),
        build=("make setup", "make dev-app"),
        then="Save your key for OpenAI under Settings > Providers, then choose OpenAI Realtime in Settings > Live conversation.",
    ),
    Agent(
        "tiptour",
        "TipTour",
        "milind-soni/tiptour-macos",
        (
            Change(
                "TipTour/Voice/LiveVoiceClient.swift",
                rf'"{ADDRESS}/v1/realtime\?model=[^"\r\n]+"',
                '"<WS>/v1/realtime?model=<MODEL>"',
            ),
        ),
        then="Open tiptour-macos.xcodeproj, choose your signing team and run it. In its settings, choose OpenAI and save your key.",
    ),
    Agent(
        "notchling",
        "Notchling",
        "Souravdey777/notchling",
        (
            Change(
                "server/llm.ts",
                r"(import \{ fetch \} from './openpersist\.mjs';\r?\n)?import fs from 'node:fs';",
                "import { fetch } from './openpersist.mjs';\nimport fs from 'node:fs';",
            ),
            Change("config.json", r'"provider": "[^"]*"', '"provider": "local"'),
            Change(
                "config.json",
                r'"local": \{\s*"url": "[^"]*",\s*"fast": "[^"]*"',
                '"local": {\n      "url": "<HTTP>/v1/",\n      "fast": "<MODEL>"',
            ),
        ),
        adds=(("chat.mjs", "server/openpersist.mjs"),),
        build=("npm ci", "npm run package -- --install"),
        then="Put your key into ~/.bob/.env as LOCAL_API_KEY=...",
    ),
    Agent(
        "kelpie",
        "Kelpie",
        "HenriGrimm/Kelpie",
        (
            Change(
                "packages/core/src/models/chat.ts",
                r"import \{ apiUrl \} from '@kelpie/protocol';(\r?\nimport \{ fetch \} from '\./openpersist\.mjs';)?",
                "import { apiUrl } from '@kelpie/protocol';\nimport { fetch } from './openpersist.mjs';",
            ),
        ),
        adds=(("chat.mjs", "packages/core/src/models/openpersist.mjs"),),
        build=(
            "npm install",
            "npm run build:driver",
            "npm run build:app",
            "open release/mac-arm64/Kelpie.app",
        ),
        then="In Settings > Models, choose Other, with <HTTP>/v1 as the Address, <MODEL> as the Model, and your key. For "
        "Use it, choose For everything, and for Screens, Send screenshots too.",
    ),
    Agent(
        "bungee",
        "Bungee",
        "sherwinvishesh/bungee",
        (
            Change(
                "packages/providers/src/shared/http.ts",
                r"import \{ Agent, fetch as (undiciFetch|direct) \} from 'undici';"
                r"(\r?\n// @ts-ignore\r?\nimport .*\r?\nconst undiciFetch: .*)?",
                """import { Agent, fetch as direct } from 'undici';
// @ts-ignore
import { fetch as live, ours } from './openpersist.mjs';
const undiciFetch: typeof direct = (url, init) => (ours(url) ? live : direct)(url, init);""",
            ),
        ),
        adds=(("chat.mjs", "packages/providers/src/shared/openpersist.mjs"),),
        build=("npm ci", "npm run setup", "open 'build/Bungee Dev.app'"),
        then="In its settings for the model, choose My own server, with <HTTP>/v1 as the address, <MODEL> as the model, and your key.",
    ),
    Agent(
        "dsdivex",
        "DSDiveX",
        "FangKuaiAAA/DSDiveX",
        (
            Change(
                "lib/agent.js",
                r"'use strict';(\r?\nconst fetch = .*)?",
                "'use strict';\nconst fetch = async (...asked) => (await import('./openpersist.mjs')).fetch(...asked);",
            ),
        ),
        adds=(("chat.mjs", "lib/openpersist.mjs"),),
        build=("npm install", "swiftc -O native/helper.swift -o native/helper", "npm start"),
        then="Under Model & Endpoint, enter <HTTP>/v1 as the address, <MODEL> as the model, and your key.",
    ),
    Agent(
        "nanoskydive",
        "NanoSkydive",
        "TianyuCodings/NanoSkydive",
        (
            Change(
                "nano.py",
                r"(        if self\.url\.geturl\(\) == '[^']*':\r?\n((            .*)?\r?\n){4})?        vendor = \{",
                """        if self.url.geturl() == '<HTTP>/v1':
            from openpersist_nano import answer

            yield from answer(self, system, text, image, deadline)
            return
        vendor = {""",
            ),
            Change(
                "nano.py",
                r"(?<=os\.environ\.get\('NANOSKYDIVE_BASE_URL'\) or )'[^']+'",
                "'<HTTP>/v1'",
            ),
            Change("nano.py", r"'--instruct', default='[^']+'", "'--instruct', default='<MODEL>'"),
            Change("nano.py", r"'--decide', default='[^']+'", "'--decide', default='<MODEL>'"),
            needs("pillow>=11", "certifi", "websockets>=15"),
        ),
        adds=(("chat.py", "openpersist_chat.py"), ("nanoskydive.py", "openpersist_nano.py")),
        build=('uv run nano.py --live "open the calculator and compute 12*7"',),
        then="Put your key into .env as NANOSKYDIVE_API_KEY=... first.",
    ),
    Agent(
        "oma-use",
        "oma-use",
        "itskaitou/oma-use",
        (
            Change(
                "lib/oma_use_cdp_live.py",
                _OMA_USE + r"(?=        payload = json\.dumps\(body,)",
                """        if self.base_url == "<HTTP>/v1":
            from oma_use_openpersist import ask

            text, ended, ms, _ = ask(self, body)
            return {"choices": [{"message": {"content": text}, "finish_reason": ended}]}, ms
        scheme, host, port, path = self._parse_url(self.base_url)
""",
            ),
            Change(
                "lib/oma_use_cdp_live.py",
                _OMA_USE + r"(?=        payload = json\.dumps\(\{\*\*body,)",
                """        if self.base_url == "<HTTP>/v1":
            from oma_use_openpersist import ask

            return ask(self, body, on_delta)
        scheme, host, port, path = self._parse_url(self.base_url)
""",
            ),
            # Its installer names every file
            lines_after(
                "install.sh",
                'install -m 0755 "$SRC_DIR/lib/oma_use_world.py" "$LIB_DIR/oma_use_world.py"',
                'install -m 0755 "$SRC_DIR/lib/oma_use_openpersist.py" "$LIB_DIR/oma_use_openpersist.py"',
                'install -m 0755 "$SRC_DIR/lib/oma_use_openpersist_chat.py" "$LIB_DIR/oma_use_openpersist_chat.py"',
            ),
        ),
        adds=(("chat.py", "lib/oma_use_openpersist_chat.py"), ("oma_use.py", "lib/oma_use_openpersist.py")),
        settings=".config/oma-use/config.toml",
        # Only the loop that looks at the screen has a live connection. What else it asks a model goes to its base_url.
        values=(("vlm", "live_vision_url", "<HTTP>/v1"), ("vlm", "live_vision_model", "<MODEL>")),
        build=("omarchy pkg add python-websockets python-certifi", "./install.sh"),
        then="Set OPENAI_API_KEY to your key before you start it.",
    ),
    Agent(
        "opensky-abhishek",
        "opensky",
        "Abhishek764/opensky",
        (
            Change(
                "src/opensky/llm.py",
                r"(    if cfg\.provider == \"openpersist\":\r?\n((        .*)?\r?\n)+)?    from opensky\.api_client import connect\r?\n",
                """    if cfg.provider == "openpersist":
        from opensky.openpersist import Client

        return Client(*cfg.resolve())
    from opensky.api_client import connect
""",
            ),
            needs("openai>=1.40", "websockets>=15"),
        ),
        adds=(("chat.py", "src/opensky/openpersist_chat.py"), ("calls.py", "src/opensky/openpersist.py")),
        build=(
            "pip install -e .",
            "opensky init --provider openpersist --base-url <HTTP>/v1 --model <MODEL>",
            'opensky run "open the calculator"',
        ),
        then="Set OPENSKY_API_KEY to your key first.",
    ),
    Agent(
        "openskydive-steelman",
        "open-skydive",
        "Steelman-Labs/open-skydive",
        (
            Change(
                "src/open_skydive/agent/model.py",
                r"on_text: TextHandler \| None\) -> Any:\r?\n(        from \.openpersist import (.*\n)+?\n)?(?=        headers = )",
                """on_text: TextHandler | None) -> Any:
        from .openpersist import Failed, respond

        try:
            return await respond(self._url.removesuffix("/responses"), self._key, body, on_text)
        except Failed as error:
            raise _Transient(self._redact(str(error))) from None

""",
            ),
            needs("httpx>=0.27,<1", "websockets>=15"),
        ),
        adds=(
            ("chat.py", "src/open_skydive/agent/openpersist_chat.py"),
            ("steelman.py", "src/open_skydive/agent/openpersist.py"),
        ),
        then="Put these into its .env, and start it again:\n  OPENAI_BASE_URL=<HTTP>/v1\n  OPENAI_MODEL=<MODEL>\n"
        "  OPENAI_API_KEY=your key",
    ),
    Agent(
        "pombagira",
        "Pombagira",
        "lorenzo-leuck/pombagira-computer-use",
        changes=(
            takes_live("src/pombagira/brain.py"),
            Change(
                "src/pombagira/brain.py",
                r"(?<=self\.client = httpx\.Client\()(mounts=live\(httpx\.Client\),)?(?=\r?\n)",
                "mounts=live(httpx.Client),",
            ),
            lines_after("scripts/app-requirements.txt", "httpx", "websockets>=15"),
        ),
        adds=http_adds("src/pombagira"),
        build=("scripts/install-app.sh",),
        then='Then open Pombagira, click Install, and choose "Another server…" as the planner, with the address <HTTP>/v1, the model <MODEL> and '
        "your key.",
    ),
    Agent(
        "line",
        "Line",
        "iamsaipreetham/line",
        changes=(
            Change(
                "backend/app/llm/openai_compat.py",
                r"from openai import AsyncOpenAI, BadRequestError(, DefaultAsyncHttpxClient)?(?=\r?\n)",
                "from openai import AsyncOpenAI, BadRequestError, DefaultAsyncHttpxClient",
            ),
            takes_live("backend/app/llm/openai_compat.py", "from ..config import settings"),
            Change(
                "backend/app/llm/openai_compat.py",
                r"base_url=self\._base_url, (http_client=.*, )?timeout=120,",
                "base_url=self._base_url, http_client=DefaultAsyncHttpxClient(mounts=live(DefaultAsyncHttpxClient)), timeout=120,",
            ),
            lines_after("backend/requirements.txt", "httpx>=0.27", "websockets>=15"),
        ),
        adds=http_adds("backend/app/llm"),
        then='Run install.bat, open You > API keys, choose "Add your own type", and enter the address <HTTP>/v1, the '
        "model <MODEL> and your key.",
    ),
    Agent(
        "parachute",
        "Parachute",
        "andrewmlu/parachute",
        changes=(
            takes_live("src/parachute/models.py"),
            Change(
                "src/parachute/models.py",
                r"(?<=self\.client = httpx\.AsyncClient\()(mounts=live\(httpx\.AsyncClient\), )?(?=timeout=)",
                "mounts=live(httpx.AsyncClient), ",
            ),
            Change("pyproject.toml", r'"websockets>=1[25]"', '"websockets>=15"'),
        ),
        adds=http_adds("src/parachute"),
        build=(
            "uv tool install --force .",
            'parachute run "find the price" --start https://example.com --api chat --base-url <HTTP>/v1 --model <MODEL>',
        ),
        then="Set PARACHUTE_API_KEY to your key first.",
    ),
    Agent(
        "opendive-sahil",
        "OpenDive",
        "sahilmahendrakar/opendive",
        changes=(
            # A sign-in to ChatGPT goes on to OpenAI.
            Change(
                "fastcu/agent/openai_responses.py",
                r"(        if not plan and opener is None:\r?\n((            .*)?\r?\n){3})?"
                r"        self\.open = opener or urllib\.request\.urlopen",
                """        if not plan and opener is None:
            from .openpersist_opendive import opened

            self.base, opener = "<HTTP>/v1", opened
        self.open = opener or urllib.request.urlopen""",
            ),
            lines_after("requirements.txt", "pyyaml", "certifi", "websockets>=15"),
        ),
        adds=(
            ("chat.py", "fastcu/agent/openpersist_chat.py"),
            ("calls.py", "fastcu/agent/openpersist.py"),
            ("opendive.py", "fastcu/agent/openpersist_opendive.py"),
        ),
        settings=".config/fastcu/settings.toml",
        values=(
            ("handoff", "mode", "online"),
            ("handoff", "provider", "openai"),
            ("handoff", "model", "<MODEL>"),
        ),
        build=("uv venv --python 3.12", "uv pip install -r requirements.txt"),
        start=".venv/bin/python -m opendive",
    ),
    Agent(
        "qwendive",
        "QwenDive",
        "SSS-Sunshine/QwenDive",
        changes=(
            takes_live("server/gateway.py", "from PIL import Image"),
            Change(
                "server/gateway.py",
                r"(?<=_http = httpx\.AsyncClient\()(\r?\n    mounts=live\(httpx\.AsyncClient\),)?(?=\r?\n)",
                "\n    mounts=live(httpx.AsyncClient),",
            ),
            Change("requirements-server.txt", r"websockets>=1[25](\.0)?(?=\r?\n)", "websockets>=15.0"),
        ),
        adds=http_adds("server"),
        then="Put these into its .env, and start it as its README says for one computer:\n  QWENDIVE_VLLM_URL=<HTTP>/v1\n"
        "  QWENDIVE_VLLM_MODEL=<MODEL>\n  QWENDIVE_API_KEY=your key\n  QWENDIVE_API_STYLE=openai",
    ),
    Agent(
        "wingmode",
        "Wingmode",
        "fursonek/wingmode",
        changes=(
            lines_after("crates/wingmode-models/src/lib.rs", "mod lines;", "mod openpersist;"),
            asks_live(
                "crates/wingmode-models/src/openai_compat.rs",
                "let resp = ",
                "http",
                ".await.map_err(|e| self.network(e))?;",
            ),
            lines_after(
                "crates/wingmode-models/Cargo.toml",
                "anthropic.workspace = true",
                BYTES,
                BODY,
                RUSTLS,
                tungstenite("0.30"),
            ),
        ),
        adds=rust_adds("crates/wingmode-models/src"),
        build=("cargo run --release -p wingmode-app",),
        then="In Settings, choose Local as the model, with the server address <HTTP>/v1, the model <MODEL> and your key.",
    ),
    Agent(
        "zerodrag",
        "ZeroDrag",
        "GeekLuffy/ZeroDrag",
        changes=(
            lines_after("crates/zerodrag-llm/src/lib.rs", "pub mod openai_compat;", "mod openpersist;"),
            Change(
                "crates/zerodrag-llm/src/openai_compat.rs",
                r"let response = (self\.http\.execute\(|crate::openpersist::execute\(&self\.http, )request\)\.await",
                "let response = crate::openpersist::execute(&self.http, request).await",
            ),
            lines_after(
                "crates/zerodrag-llm/Cargo.toml", 'base64 = "0.22"', BODY, RUSTLS, tungstenite("0.26")
            ),
        ),
        adds=rust_adds("crates/zerodrag-llm/src"),
        build=("cargo run --release -p zerodrag-app",),
        then="In its settings, choose OpenAI, with the address <HTTP>/v1, the model <MODEL> and your key.",
    ),
    Agent(
        "paraglide",
        "Paraglide",
        "priyanshusaini105/paraglide",
        changes=(
            Change(
                "src/main.rs",
                r"(?m)^mod llm; // model providers \(OpenAI-compatible\)(\r?\nmod openpersist;)?(?=\r?$)",
                "mod llm; // model providers (OpenAI-compatible)\nmod openpersist;",
            ),
            asks_live(
                "src/llm.rs",
                "let resp = ",
                'req(self.http.post(format!("{}/{path}", base_url(vendor)?)).bearer_auth(&key))',
                ".await?;",
            ),
            # Its words go to one model, its pictures to another, and a third says if it is done.
            *(
                Change(
                    f"src/agent/{file}.rs",
                    rf'const {name}: &str = "[^"]*"',
                    f'const {name}: &str = "local:<MODEL>"',
                )
                for file, name in (
                    ("mod", "STRONGER"),
                    ("mod", "PLANNER"),
                    ("understand", "MODEL"),
                    ("understand", "FALLBACK"),
                )
            ),
            Change(
                "src/agent/mod.rs", r'verify_done\(&client, "[^"]*",', 'verify_done(&client, "local:<MODEL>",'
            ),
            lines_after("Cargo.toml", 'anyhow = "1.0.105"', BYTES, BODY, RUSTLS, tungstenite("0.30")),
        ),
        adds=rust_adds("src"),
        build=("cargo run --release -- ui",),
        then="Put these into its .env first:\n  PARAGLIDE_BASE_URL=<HTTP>/v1\n  LOCAL_API_KEY=your key",
    ),
    Agent(
        "nanodive",
        "Nanodive",
        "Nanodiveapp/nanodive",
        changes=(
            lines_after("src-tauri/src/main.rs", "mod models;", "mod openpersist;"),
            asks_live(
                "src-tauri/src/providers.rs",
                "let res = ",
                "req.json(&body)",
                ".await.map_err(|e| connect_error(r, e))?;",
            ),
            lines_after("src-tauri/Cargo.toml", 'serde_json = "1"', BYTES, BODY, tungstenite("0.24")),
        ),
        adds=rust_adds("src-tauri/src"),
        build=("npm install", "npm run dev"),
        then="In its settings, choose Custom (OpenAI-compatible), with the address <HTTP>/v1, the model <MODEL> and your key.",
    ),
    Agent(
        "mikuda",
        "Mikuda",
        "ferdousmikdad/Mikuda",
        changes=(
            lines_after("src/main.rs", "mod notes;", "mod openpersist;"),
            Change(
                "src/brain/messages.rs",
                r"(request\.send\(body\.as_str\(\)\)|crate::openpersist::send\(request, body\.as_bytes\(\)\))(?=\r?\n)",
                "crate::openpersist::send(request, body.as_bytes())",
            ),
        ),
        adds=rust_adds("src", "ureq.rs", "native_tls.rs"),
        build=("cargo run --release -- app",),
        then="In Settings, Brain, choose your own server, with the address <HTTP>/v1, the model <MODEL> and your key.",
    ),
    Agent(
        "opendive-sourabh",
        "OpenDive",
        "sourabhsinha396/opendive",
        changes=(
            lines_after("crates/model/src/lib.rs", "pub mod ollama;", "mod openpersist;"),
            Change(
                "crates/model/src/transport.rs",
                r"read\((request\.send\(body\)|crate::openpersist::send\(request, body\)), url\)",
                "read(crate::openpersist::send(request, body), url)",
            ),
            lines_after("crates/model/Cargo.toml", 'ureq = "3"', RUSTLS, tungstenite("0.30")),
        ),
        adds=rust_adds("crates/model/src", "ureq.rs"),
        build=("cargo run -p opendive-native",),
        then="Then press Add a model, and choose Server, with the address <HTTP>/v1, the model <MODEL> and your key.",
    ),
    Agent(
        "spacelaunch",
        "SpaceLaunch",
        "RitvikDayal/spacelaunch",
        changes=(
            lines_after("src/lib.rs", "pub mod mcp;", "mod openpersist;"),
            Change(
                "src/agent.rs",
                r"(request\.send\(body\.to_string\(\)\)|"
                r"crate::openpersist::send\(request, body\.to_string\(\)\.as_bytes\(\)\))(?=\r?\n)",
                "crate::openpersist::send(request, body.to_string().as_bytes())",
            ),
            lines_after("Cargo.toml", 'ureq = "=3.6.0"', RUSTLS, tungstenite("0.30")),
        ),
        adds=rust_adds("src", "ureq.rs"),
        build=("cargo run --release -- orb",),
        then="Put this into its settings file first, %APPDATA%\\spacelaunch\\config.json on Windows and "
        "~/.config/spacelaunch/config.json on a Mac:\n"
        '  { "default": "openpersist", "agents": { "openpersist":\n'
        '    { "url": "<HTTP>/v1", "model": "<MODEL>", "thousandths": true } } }\n'
        "If the server needs a key, save it in SpaceLaunch's Settings.",
    ),
    Agent(
        "charlie",
        "Charlie",
        "ItisPhoenix/Charlie",
        changes=(
            lines_after("app/src-tauri/src/lib.rs", "mod onboarding;", "mod openpersist;"),
            Change(
                CHARLIE + "local_tools.rs",
                r"before_deadline\(deadline, true, (request\.send\(\)|crate::openpersist::send\(request\))\)",
                "before_deadline(deadline, true, crate::openpersist::send(request))",
            ),
            lines_after(
                "app/src-tauri/Cargo.toml", 'flate2 = "1"', BYTES, BODY, tungstenite("0.30", "native-tls")
            ),
            asks_live(CHARLIE + "judge.rs", "let response = ", "request", ".await.map_err("),
            asks_live(CHARLIE + "mod.rs", "let response = ", "request", ".await.map_err("),
            Change(
                CHARLIE + "mod.rs",
                r"\.timeout\(timeout\)\r?\n        \.json\(&body\);\r?\n    let response = "
                r"(request\r?\n        \.send\(\)|crate::openpersist::send\(request\))",
                ".timeout(timeout)\n        .json(&body);\n    let response = crate::openpersist::send(request)",
            ),
            asks_live(
                CHARLIE + "mod.rs",
                "                ",
                'with_key(http().post(format!("{base}/chat/completions")).json(&body), key.clone(), &base)',
                "",
            ),
            Change(
                CHARLIE + "mod.rs",
                r"let response = (with_key\(request, key, base\)\r?\n        \.send\(\)|"
                r"crate::openpersist::send\(with_key\(request, key, base\)\))",
                "let response = crate::openpersist::send(with_key(request, key, base))",
            ),
            asks_live(CHARLIE + "mod.rs", "match ", "with_key(request, key, &base)", ".await {"),
            Change(
                CHARLIE + "mod.rs",
                r"let response = match (crate::openpersist::send\()?http\(\)\r?\n(        \..*\r?\n){2}        \.json\(&body\)"
                r"(\)|\r?\n        \.send\(\))",
                "let response = match crate::openpersist::send(http()\n"
                '        .post(format!("{base}/chat/completions"))\n'
                "        .timeout(std::time::Duration::from_secs(5))\n        .json(&body))",
            ),
        ),
        adds=rust_adds("app/src-tauri/src", tls="native_tls.rs"),
        build=("cd app", "pnpm install", "pnpm run tauri:dev"),
        then="In Settings, under Brain, choose Custom, with the address <HTTP>/v1, the model <MODEL> and your key.",
    ),
    # Its live connection is the one for OpenAI's Realtime models, and it takes a model with another name for one that has
    # none. The small questions beside it go to addresses that we don't have. This keeps your key away from OpenAI.
    Agent(
        "blueski",
        "Blueski",
        "gvbytes/BlueSki",
        (
            Change(
                "app/Sources/GeminiLive.swift",
                rf'"{ADDRESS}/v1/realtime\?model=[^"]+"',
                '"<WS>/v1/realtime?model=<MODEL>"',
            ),
            # Over WebRTC it draws a picture once, and a still screen then never arrives.
            Change(
                "app/Sources/GeminiLive.swift",
                r"if primaryMode == \.openAIRealtime && voiceEnabled( && false)? \{",
                "if primaryMode == .openAIRealtime && voiceEnabled && false {",
            ),
            Change(
                "app/Sources/Providers.swift",
                r'return (low\.contains\("realtime"\) \|\| low\.contains\("terra"\) \|\| hasCustomRTC|!low\.isEmpty)',
                "return !low.isEmpty",
            ),
            Change(
                "app/Sources/Providers.swift",
                r'base = "https?://[^/"\\]+/v1/"',
                'base = "<HTTP>/v1/"',
            ),
            Change(
                "app/Sources/OpenAIResponsesSocket.swift", rf'"{ADDRESS}/v1/responses"', '"<WS>/v1/responses"'
            ),
            Change(
                "windows/src/voice/live.rs",
                rf'Wire::OpenAi => (with_model\("{ADDRESS}/v1/realtime"\)\?|"{ADDRESS}/v1/realtime\?model=[^"]+"\.into\(\)),',
                'Wire::OpenAi => "<WS>/v1/realtime?model=<MODEL>".into(),',
            ),
            Change(
                "windows/src/voice/live.rs",
                r'(url::Url::parse_with_params\("[^"]+/v1/realtime/calls", \[\("model", &cfg\.model\)\]\)\.ok\(\)\?\.into\(\)'
                r'|"[^"]+/v1/realtime/calls\?model=[^"]+"\.into\(\))',
                '"<HTTP>/v1/realtime/calls?model=<MODEL>".into()',
            ),
            Change(
                "windows/src/brain/mod.rs",
                r"Kind::OpenAi( if live)? => Some\(P::OpenAi\)",
                "Kind::OpenAi => Some(P::OpenAi)",
            ),
            Change(
                "windows/src/brain/http.rs", rf'Kind::OpenAi => "{SITE}/v1/"', 'Kind::OpenAi => "<HTTP>/v1/"'
            ),
            Change("windows/src/brain/responses.rs", rf'"{ADDRESS}/v1/responses"', '"<WS>/v1/responses"'),
        ),
        build=("./scripts/install.sh --install-applications --open",),
        then="In its settings, choose OpenAI and put in your key. On Windows, build it with "
        "`.\\windows\\build.ps1 -Install` instead, and choose OpenAI under Voice too.",
    ),
    Agent(
        "deskdive",
        "DeskDive",
        "lymvista/DeskDive",
        settings=".config/deskdive/deskdive.toml",
        values=(
            ("routing", "brain", "openpersist"),
            ("routing", "speech", "passthrough"),
            ("providers.openpersist", "kind", "openai"),
            ("providers.openpersist", "protocol", "openai-realtime"),
            ("providers.openpersist", "endpoint", "<WS>/v1"),
            ("providers.openpersist", "model", "<MODEL>"),
            ("providers.openpersist", "api_key_env", "OPENAI_API_KEY"),
        ),
        start="deskdive ui",
    ),
    Agent(
        "miniskydive",
        "MiniSkydive",
        "MiG-NJU/MiniSkydive",
        then="In MiniSkydive's settings, under API & Model, choose OpenAI Realtime and enter:\n"
        "  URL    <WS>\n  Model  <MODEL>\n  Key    your key",
    ),
    Agent(
        "opensky",
        "Opensky",
        "saadkamal/opensky",
        (OPENSKY, OPENSKY_KEY),
        build=NPM,
        start="npm start",
        then=AGAIN,
    ),
    Agent(
        "jiwa", "Jiwa", "AryaBandhu/jiwa", (OPENSKY, OPENSKY_KEY), build=NPM, start="npm start", then=AGAIN
    ),
    Agent(
        "anydive",
        "AnyDive",
        "jd-opensource/AnyDive",
        (opensky("anydive/app"),),
        build=("cd anydive", *NPM),
        start="npm start",
        then="Choose OpenAI API · Realtime in its settings.",
    ),
    Agent(
        "skydivekit",
        "SkydiveKit",
        "weishuyue/SkydiveKit",
        (opensky("desktop/app"),),
        build=("cd desktop", *NPM),
        start="npm start",
        then="Choose OpenAI API · Realtime in its settings.",
    ),
    Agent(
        "lingyu",
        "Lingyu",
        "zejazefugob456-ctrl/lingyu",
        (OPENSKY, OPENSKY_KEY),
        build=("npm install",),
        start="npm start",
        then="Choose GPT-4o Realtime in its settings.",
    ),
    Agent(
        "opendive",
        "Opendive",
        "elreco/opendive",
        (OPENSKY,),
        build=(*NPM, "npm run driver"),
        start="npm start",
        then=AGAIN,
    ),
    Agent(
        "opendive",
        "Opendive",
        "BOT-HARI-01/opendive",
        (
            Change(
                "src/live.ts",
                rf"`(?!wss://openrouter){ADDRESS}/v1/realtime\?model=(\$\{{encodeURIComponent\(opts\.model\)\}}|[^`$]+)`",
                "`<WS>/v1/realtime?model=<MODEL>`",
            ),
        ),
        build=("npm install",),
        start="npm start",
        env=(("OPENDIVE_LIVE_PROVIDER", "openai"),),
    ),
    Agent(
        "openskydrive",
        "OpenSkyDrive",
        "OpenSkyDrive/openskydrive",
        (
            Change("crates/osd-engine/src/realtime.rs", rf'"{ADDRESS}/v1/realtime"', '"<WS>/v1/realtime"'),
            Change("crates/osd-engine/src/key_check.rs", rf'"{SITE}/v1/models"', '"<HTTP>/v1/models"'),
            # Finding small things on the screen asks another OpenAI model. This keeps your key away from OpenAI.
            Change("crates/osd-engine/src/locate.rs", rf'"{SITE}/v1/responses"', '"<HTTP>/v1/responses"'),
            Change(
                "crates/openskydrive/src/main.rs",
                r'(?<=\[arg\(long, default_value = ")[^"]+(?="\)\]\n    model: String)',
                "<MODEL>",
            ),
        ),
        build=("scripts/bundle.sh release", "open target/OpenSkyDrive.app"),
        then="Paste your key where it asks for one.",
    ),
    Agent(
        "divemakeup",
        "Dive Makeup",
        "web-casa/divemakeup",
        (
            Change(
                "internal/config/config.go",
                rf'EndpointOpenAIRealtime = "{ADDRESS}" \+ OpenAIRealtimePath',
                'EndpointOpenAIRealtime = "<WS>" + OpenAIRealtimePath',
            ),
            # It takes only addresses that it knows, without a port.
            Change(
                "internal/config/config.go",
                r"func VerifyOfficialWSSEndpoint\(raw string\) error \{( if raw == EndpointOpenAIRealtime \{ return nil \})?",
                "func VerifyOfficialWSSEndpoint(raw string) error { if raw == EndpointOpenAIRealtime { return nil }",
            ),
            Change(
                "internal/adapters/realtime/openai/provider.go",
                r'q\.Set\("model", (model|"[^"]+")\)',
                'q.Set("model", "<MODEL>")',
            ),
        ),
        build=("go build -o bin/ ./cmd/...", "./bin/dive-launcher --lang en"),
        then="In its settings, choose OpenAI API as the platform for live guidance, and paste your key.",
    ),
    Agent(
        "openskydive",
        "openSkydive",
        "ThinkFlowLab/openSkydive",
        (
            Change(
                "bridge/openskydive_bridge/live_openai_realtime.py",
                rf'(?m)^URL = f?"{ADDRESS}/v1/realtime\?model=[^"]+"',
                'URL = "<WS>/v1/realtime?model=<MODEL>"',
            ),
        ),
        then="Start it with scripts/start.sh, or scripts\\build-exe.ps1 -Install on Windows. In Settings > Voice, choose "
        "GPT Realtime and paste your key.",
    ),
    Agent(
        "openskydive",
        "Valen Skydive",
        "Valen-Team/Valen-Skydive",
        (
            Change(
                "desktop/chat-vision.mjs",
                r"import \{ isLoopbackUrl \} from '\.\./src/key-detect\.mjs'(\r?\nimport .* from '\./openpersist\.mjs')?",
                "import { isLoopbackUrl } from '../src/key-detect.mjs'\n"
                "import { fetch as live, ours } from './openpersist.mjs'",
            ),
            # It brings a client of its own for every request.
            Change(
                "desktop/chat-vision.mjs",
                r"const url = provider\.chatUrl instanceof URL \? .*(\r?\n  if \(ours\(url\)\) send = live)?",
                "const url = provider.chatUrl instanceof URL ? provider.chatUrl : new URL(String(provider.chatUrl))\n"
                "  if (ours(url)) send = live",
            ),
            Change(
                "desktop/probe.mjs",
                r"import \{ probeCodex \} from '\./codex-planner\.mjs'(\r?\nimport .* from '\./openpersist\.mjs')?",
                "import { probeCodex } from './codex-planner.mjs'\nimport { fetch } from './openpersist.mjs'",
            ),
        ),
        adds=(("chat.mjs", "desktop/openpersist.mjs"),),
        build=(*NPM, "npx install-electron", "npm start"),
        then="Where it asks for a model, choose Third-party Proxy and Chat Completions, with <HTTP>/v1 as the address, "
        "<MODEL> as the model, and your key.",
    ),
)


def plain(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def find(name: str, folder: Path) -> Agent:
    """Two projects are called Opendive, and two Open Skydive. The folder tells which one it is."""
    found = [a for a in AGENTS if plain(name) in (plain(a.name), plain(a.repository))]
    if not found:
        names = ", ".join(dict.fromkeys(a.name for a in AGENTS))
        raise Problem(
            f"I don't know {name}. I can connect {names}.\nAny other agent that speaks OpenAI's Realtime format "
            "works too, by hand: docs/agents.md says how."
        )
    return next((a for a in found if a.changes and _is_in(a, folder)), found[0])


def _is_in(agent: Agent, folder: Path) -> bool:
    return all(_place(folder, c.file).is_file() for c in agent.changes + agent.here_only)


def _place(folder: Path, file: str) -> Path:
    """In a copy of the code its Python package is in src. Some installed apps keep that a folder deeper."""
    found = [p for deep in ("src/*", "*/src/*") for p in sorted(folder.glob(f"{deep}/live/openai.py"))]
    return folder / file.replace("<PACKAGE>", found[0].parents[1].as_posix() if found else "src/freefall")


# What a server says about itself


def ask(address: str, key: str, model: str) -> Server:
    address = address.rstrip("/").removesuffix("/v1")
    if not re.fullmatch(r"wss?://[\w.\-]+(:\d+)?|wss?://\[[\da-f:]+\](:\d+)?", address):
        raise Problem(f"{address} is not an address such as {HERE} or wss://live.example.com")
    server = Server(address, "")
    if not server.here and address.startswith("ws://"):
        raise Problem("Your key, voice and screen must not go over an open connection. Use a wss:// address.")
    request = Request(f"{server.http}/v1/models", headers={"Authorization": f"Bearer {key}"} if key else {})
    opener = build_opener(*[ProxyHandler({})] * server.here)  # a proxy can't reach this computer
    try:
        with opener.open(request, timeout=30) as answer:
            models = json.load(answer)["data"]
    except HTTPError as e:
        if e.code == 401:
            raise Problem(f"{address} did not take the key. Set OPENPERSIST_KEY to a working one.") from None
        raise Problem(f"{address} answered {e.code}.") from None
    except (OSError, ValueError, KeyError):
        start = "Start it with `openpersist up`" if server.here else "Check OPENPERSIST_SERVER"
        raise Problem(f"There is no openpersist at {address}. {start}, and try again.") from None
    names = [m["id"] for m in models]
    if model and model not in names:
        raise Problem(f"{address} has no model {model}. It has {', '.join(names)}.")
    # These agents watch, listen and act. The first model that can do all of it is the one.
    able = [
        m["id"] for m in models if {"image", "audio"} <= set(m.get("input_modalities", ())) and m.get("tools")
    ]
    chosen = model or next(iter(able or names), "")
    if not re.fullmatch(r"[\w.:/@-]+", chosen):
        raise Problem(f"{address} has no model that can be used here.")
    return Server(address, chosen, bool(key))


# Changing files


def change(agent: Agent, server: Server, folder: Path) -> list[Path]:
    """Changes all of the agent's files, or none if one is not as expected. Returns those that are different now."""
    texts: dict[Path, str] = {}
    before: dict[Path, str] = {}
    for c in agent.changes + (agent.here_only if server.ws.startswith("ws://") else ()):
        file = _place(folder, c.file)
        if not file.is_file():
            if c.optional:
                continue
            raise Problem(
                f"Run this in {agent.title}'s folder, which has {file.relative_to(folder).as_posix()} in it. To get it:\n\n"
                f"git clone https://github.com/{agent.repository}"
            )
        if file not in texts:
            texts[file] = before[file] = file.read_bytes().decode("utf-8")
        if c.unless and c.unless in before[file]:
            continue
        new = server.fill(c.new).replace("\\", r"\\")
        changed, times = re.subn(c.old, new, texts[file])
        if times == 1:
            texts[file] = changed
        elif not c.optional:
            raise Problem(
                f"{agent.title} has changed since we tested it: {c.file} looks different. Nothing was changed. "
                "docs/agents.md says how to connect it by hand."
            )
    for ours, place in agent.adds:
        file = _place(folder, place)
        if agent.download and not file.parent.is_dir():  # the ready-made app does without
            agent = replace(agent, unset=())  # it would ask our model for pixels
            if not server.ws.startswith("wss://"):  # but its own file there takes only encrypted addresses
                agent = replace(agent, values=tuple(v for v in agent.values if v != PLANNER))
            continue
        before[file] = file.read_text(encoding="utf-8") if file.exists() else ""
        texts[file] = server.fill((Path(__file__).parent / "into" / ours).read_text(encoding="utf-8"))
    if agent.settings:
        file = (folder if agent.settings_here else Path.home()) / agent.settings
        before[file] = file.read_bytes().decode("utf-8-sig") if file.exists() else ""
        if not file.exists():
            agent = replace(agent, values=agent.values + agent.fresh)
        chosen = tuple(value for value in agent.unset if not _is_theirs(before[file], value[1]))
        agent = replace(agent, values=agent.values + chosen)
        texts[file] = before[file]
        for table, name, value in agent.values:
            texts[file] = setting(texts[file], table, name, server.fill(value))
        _check(file, before[file], texts[file], agent, server)
    different = [file for file in texts if texts[file] != before[file]]
    for file in different:
        file.parent.mkdir(parents=True, exist_ok=True)
        copy = file.with_name(f"{file.name}.before-openpersist")
        if (
            file.name == Path(agent.settings).name and before[file] and not copy.exists()
        ):  # git has the others
            copy.write_bytes(before[file].encode("utf-8"))
        file.write_bytes(texts[file].encode("utf-8"))
    return different


def setting(text: str, table: str, name: str, value: str | bool | int) -> str:
    """Sets one value in a TOML file, and leaves everything else as it is, comments too."""
    line = f"{name} = {json.dumps(value)}"
    lines = text.splitlines()
    start = 0
    if table:
        head = re.compile(rf"\s*\[\s*{re.escape(table)}\s*\]\s*(#.*)?")
        start = next((i + 1 for i, old in enumerate(lines) if head.fullmatch(old)), -1)
        if start < 0:
            return "\n".join([*lines, *([""] if lines else []), f"[{table}]", line]) + "\n"
    end = next((i for i in range(start, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
    at = next((i for i in range(start, end) if re.match(rf"\s*{re.escape(name)}\s*=", lines[i])), None)
    if at is None:
        while end > start and not lines[end - 1].strip():
            end -= 1
        lines.insert(end, line)
    else:
        lines[at] = line
    return "\n".join(lines) + "\n"


def _is_theirs(text: str, name: str) -> bool:
    """Whether they picked another company for this. One of OpenAI's goes to our address now, and needs our model."""
    try:
        return not str(tomllib.loads(text).get(name, "openai:")).startswith(("openai:", "openai-realtime:"))
    except tomllib.TOMLDecodeError:  # `_check` says so
        return False


def _check(file: Path, before: str, after: str, agent: Agent, server: Server) -> None:
    """A settings file can be written in ways that `setting` doesn't know. Then it is better left alone."""
    try:
        wanted, got = tomllib.loads(before), tomllib.loads(after)
        for table, name, value in agent.values:
            place = wanted
            for part in filter(None, table.split(".")):
                place = place.setdefault(part, {})
            place[name] = server.fill(value)
        if wanted == got:
            return
    except (tomllib.TOMLDecodeError, AttributeError, TypeError):
        pass
    lines = "\n".join(
        f"{f'[{table}] ' if table else ''}{name} = {json.dumps(server.fill(value))}"
        for table, name, value in agent.values
    )
    raise Problem(
        f"I can't change {file} safely, so nothing was changed. Set these in it yourself:\n\n{lines}"
    )


# The command


CHECK = """{0} has a safety check that asks a model at OpenAI. Through openpersist it gets no answer.
{0} also has an offline check, which can't look at the screen."""


def wants_offline(agent: Agent, answer: bool | None) -> bool:
    """Whether to turn on the agent's offline safety check. That is for its owner to say, on the command line or here."""
    if not agent.offline or answer is not None:
        return bool(agent.offline and answer)
    if not sys.stdin.isatty():
        return False
    print(CHECK.format(agent.title))
    return input("Use the offline one from now on? [y/N] ").strip().lower() in ("y", "yes")


def connect(agent: Agent, server: Server, folder: Path, offline: bool = False) -> str:
    """Does it, and says what is left to do. `offline` turns on the agent's own offline safety check."""
    if agent.offline and not offline:
        checks = [
            "  left its safety check as it is. It asks a model at OpenAI, and gets no answer here.",
            f"  To use its offline one instead: openpersist connect {agent.name} --offline-check",
        ]
    elif agent.offline:
        agent = replace(
            agent, values=agent.values + agent.offline, here_only=agent.here_only + agent.offline_here
        )
        checks = ["  turned on its offline safety check"]
        if agent.offline_here and server.ws.startswith("ws://"):
            checks.append("  took out its `check` tool, which says yes to everything offline")
    else:
        checks = []
    changed = change(agent, server, folder)
    if sys.platform == "darwin":
        for name, value in agent.defaults:
            subprocess.run(["defaults", "write", agent.app, name, server.fill(value)], check=True)
    connected = agent.values or any(not c.optional for c in agent.changes)
    said = [f"{agent.title} now uses {server.model} at {server.ws}." if connected else ""]
    added = {_place(folder, place) for _, place in agent.adds}
    for file in changed:
        what = "added" if file in added else "changed"
        said.append(f"  {what} {file.relative_to(folder) if file.is_relative_to(folder) else file}")
    said += checks
    terminal = agent.terminal and sys.platform != "darwin"
    if terminal:
        agent = replace(agent, build=(), start=agent.terminal, then="")
    commands = [] if agent.download and server.ws.startswith("wss://") else list(agent.build)
    if agent.start:
        commands.append(starting(agent, server.key))
    if commands:
        said += ["", "Now run:", "", *(f"  {server.fill(command)}" for command in commands)]
    if agent.then:
        said += ["", server.fill(agent.then)]
        if not server.key and "key" in agent.then:
            said += ["This server has no keys, so any word will do as the key."]
    return "\n".join(said).strip("\n")


def starting(agent: Agent, key: bool, windows: bool = os.name == "nt") -> str:
    if windows:
        value = "$env:OPENPERSIST_KEY" if key else '"none"'
        more = "".join(f'$env:{name} = "{setting}"; ' for name, setting in agent.env)
        return f"$env:OPENAI_API_KEY = {value}; {more}{agent.start}"
    value = '"$OPENPERSIST_KEY"' if key else "none"
    more = "".join(f"{name}={setting} " for name, setting in agent.env)
    return f"OPENAI_API_KEY={value} {more}{agent.start}"


def main(arguments: list[str]) -> None:
    names = ", ".join(dict.fromkeys(a.name for a in AGENTS))
    p = argparse.ArgumentParser(
        prog="openpersist connect",
        description="Make an open source agent use openpersist. Run it in the agent's folder. The server and the key "
        f"come from OPENPERSIST_SERVER and OPENPERSIST_KEY; without them it is the one on this computer, {HERE}.",
    )
    p.add_argument("agent", help=names)
    p.add_argument("--model", default="", help="instead of the server's first model that sees and hears")
    p.add_argument(
        "--offline-check",
        action=argparse.BooleanOptionalAction,
        help="for Freefall and those built on it: whether to use the agent's own offline safety check, as the other one "
        "asks a model at OpenAI. Without this, it asks you",
    )
    a = p.parse_args(arguments)
    folder = Path.cwd()
    try:
        agent = find(a.agent, folder)
        server = ask(
            os.environ.get("OPENPERSIST_SERVER") or HERE, os.environ.get("OPENPERSIST_KEY", ""), a.model
        )
        print(connect(agent, server, folder, wants_offline(agent, a.offline_check)))
    except Problem as e:
        sys.exit(str(e))
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit(f"That did not work: {e}")
