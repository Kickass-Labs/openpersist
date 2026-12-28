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
        host = urlsplit(self.ws).hostname
        given = (("WS", self.ws), ("HTTP", self.http), ("MODEL", self.model), ("HOST", host))
        for name, value in given:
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
    adds: tuple[tuple[str, str], ...] = ()  # files of ours from `into`, and where they go in its folder
    settings: str = ""  # its settings file, in the home folder
    settings_here: bool = False  # or in its own
    values: tuple[tuple[str, str, str | bool | int], ...] = ()  # table, setting, value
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
def session(file: str, delegate: str, name: str = "configuration") -> Change:
    before = re.escape(delegate)
    return Change(
        file,
        rf"URLSession\(configuration: (OpenpersistChat\.into\({name}\)|{name}), delegate: {before},",
        f"URLSession(configuration: OpenpersistChat.into({name}), delegate: {delegate},",
    )


# What ours needs besides the packages of an agent in Python. `after` is one of those.
def needs(after: str, *packages: str) -> Change:
    more = "".join(f', "{package}"' for package in packages)
    return Change("pyproject.toml", rf'"{re.escape(after)}"({re.escape(more)})?,', f'"{after}"{more},')


# Opensky's own words for its other connections say so, those for the live one don't, and OpenDive's neither. The model then
# gives "type" a place, which both leave out, so the text lands nowhere. Holo4 35B always scrolled up to get further down,
# although Opensky's description of dy says which way is which.
CLICK_FIRST = Change(
    "app/realtime.js",
    r'instructions \+ ("\\nTo type into a field, [^"]*" \+ )?"\\nUser preferences: " \+ this\.preferences',
    'instructions + "\\nTo type into a field, click it first. type takes no x,y and writes where the last click was. '
    'To see what is further down, scroll with a positive dy, such as 600. A negative dy goes back up." + '
    '"\\nUser preferences: " + this.preferences',
    optional=True,
)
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
    # Its `check` has a second model look at the screen. Without one (`decider` below) it says yes to every question.
    # The model here sees the screen itself, and can wait for something on it, so it does without.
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
LIVE = (("liveProvider", "openai-realtime:<MODEL>"),)
FREEFALL_SETTINGS = (
    ("", "live_provider", "openai-realtime:<MODEL>"),
    ("", "decider", "local"),  # its safety check, which would otherwise ask an OpenAI model at our address
    ("base_urls", "openai", "<HTTP>/v1"),
)

AGENTS = (
    Agent(
        "freefall",
        "Freefall",
        "walidboulanouar/freefall",
        here_only=FREEFALL,
        adds=FREEFALL_ADDS,
        settings=".config/freefall/config.toml",
        values=(*FREEFALL_SETTINGS, PLANNER),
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
        values=(PLANNER, ("", "decider", "local"), ("base_urls", "openai", "<HTTP>/v1")),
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
        # Its instructions for the other connections say so, those for the live one don't
        (
            Change(
                "src/skydive_agent/llm/realtime_bridge.py",
                r'"  scroll X Y DX DY[^"]*\\n"',
                '"  scroll X Y DX DY   (DY>0 scrolls down, DY<0 scrolls up)\\n"',
                optional=True,
            ),
        ),
        then="In MiniSkydive's settings, under API & Model, choose OpenAI Realtime and enter:\n"
        "  URL    <WS>\n  Model  <MODEL>\n  Key    your key",
    ),
    Agent(
        "opensky",
        "Opensky",
        "saadkamal/opensky",
        (OPENSKY, OPENSKY_KEY, CLICK_FIRST),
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
        (OPENSKY, CLICK_FIRST),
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
        "Open Skydive",
        "Valen-Team/open-skydive",
        (
            Change(
                "desktop/openai-realtime.mjs",
                rf"OPENAI_REALTIME_ENDPOINT = '{ADDRESS}/v1/realtime[^']*'",
                "OPENAI_REALTIME_ENDPOINT = '<WS>/v1/realtime?model=<MODEL>'",
            ),
            Change(
                "desktop/openai-realtime.mjs",
                r"url\.protocol === 'wss:' && url\.hostname === '[^']+'",
                "url.protocol === 'wss:' && url.hostname === '<HOST>'",
            ),
        ),
        build=(*NPM, "npx install-electron"),
        start="npm start",
        then="Then start the live voice, with OpenAI Realtime as its provider.",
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
            if all(one.optional for one in agent.changes):  # it connects by its settings alone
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


def connect(agent: Agent, server: Server, folder: Path) -> str:
    """Does it, and says what is left to do."""
    changed = change(agent, server, folder)
    if sys.platform == "darwin":
        for name, value in agent.defaults:
            subprocess.run(["defaults", "write", agent.app, name, server.fill(value)], check=True)
    connected = agent.values or any(not c.optional for c in agent.changes)
    said = [f"{agent.title} now uses {server.model} at {server.ws}." if connected else ""]
    for file in changed:
        said.append(f"  changed {file.relative_to(folder) if file.is_relative_to(folder) else file}")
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
    return "\n".join(said).strip()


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
    a = p.parse_args(arguments)
    folder = Path.cwd()
    try:
        agent = find(a.agent, folder)
        server = ask(
            os.environ.get("OPENPERSIST_SERVER") or HERE, os.environ.get("OPENPERSIST_KEY", ""), a.model
        )
        print(connect(agent, server, folder))
    except Problem as e:
        sys.exit(str(e))
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit(f"That did not work: {e}")
