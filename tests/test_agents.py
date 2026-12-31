"""`openpersist connect`, on small files that look like the agents' own. evals/agents runs the real ones."""

import json
import subprocess
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from openpersist import agents
from openpersist.agents import Problem, Server, ask, connect, find, setting, starting

HERE = Server("ws://127.0.0.1:8080", "gemma-4-12b")
AWAY = Server("wss://live.example.com", "qwen3.5-9b")
DOCS = Path(__file__).parents[1] / "docs"

REALTIME = 'new WebSocket(\n  "wss://api.openai.com/v1/realtime?model=" + encodeURIComponent(model),\n);\n'
INSTRUCTIONS = 'instructions:\n  instructions + "\\nUser preferences: " + this.preferences,\n'
CHECK = 'const checks = {\n  openai: (model) => ["https://api.openai.com/v1/models/" + model],\n};\n'


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(agents.sys, "platform", "linux")
    return home


@pytest.fixture
def opensky(tmp_path):
    folder = tmp_path / "opensky"
    (folder / "app").mkdir(parents=True)
    (folder / "app/realtime.js").write_text(REALTIME)
    (folder / "app/connections.js").write_text(CHECK)
    return folder


def test_an_agent_is_pointed_at_the_server(opensky):
    said = connect(find("Opensky", opensky), HERE, opensky)
    address = '"ws://127.0.0.1:8080/v1/realtime?model=" + encodeURIComponent("gemma-4-12b")'
    assert address in (opensky / "app/realtime.js").read_text()
    assert '["http://127.0.0.1:8080/v1/models"]' in (opensky / "app/connections.js").read_text()
    assert "npm start" in said


def test_connecting_again_takes_another_server(opensky):
    for server in (HERE, AWAY, AWAY):
        connect(find("opensky", opensky), server, opensky)
    text = (opensky / "app/realtime.js").read_text()
    assert '"wss://live.example.com/v1/realtime?model=" + encodeURIComponent("qwen3.5-9b")' in text


def test_an_agents_instructions_stay_as_they_are(opensky, tmp_path):
    file = opensky / "app/realtime.js"
    file.write_text(REALTIME + INSTRUCTIONS)
    connect(find("opensky", opensky), HERE, opensky)
    assert file.read_text().endswith(INSTRUCTIONS)
    folder = tmp_path / "freefall/src/freefall/live"
    folder.mkdir(parents=True)
    (folder / "openai.py").write_text(FREEFALL)
    connect(find("freefall", tmp_path / "freefall"), HERE, tmp_path / "freefall")
    text = (folder / "openai.py").read_text()
    assert text[text.index("session") :] == FREEFALL[FREEFALL.index("session") :]


def test_miniskydive_takes_the_address_in_its_settings(tmp_path):
    said = connect(find("miniskydive", tmp_path), HERE, tmp_path)
    assert said.startswith("In MiniSkydive's settings")


def test_an_agent_that_has_changed_is_left_alone(opensky):
    (opensky / "app/connections.js").write_text("// moved")
    with pytest.raises(Problem, match="Nothing was changed"):
        connect(find("opensky", opensky), HERE, opensky)
    assert (opensky / "app/realtime.js").read_text() == REALTIME


def test_the_wrong_folder_says_how_to_get_the_agent(tmp_path):
    with pytest.raises(Problem, match="git clone https://github.com/saadkamal/opensky"):
        connect(find("opensky", tmp_path), HERE, tmp_path)


def test_two_agents_with_one_name_are_told_apart(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/live.ts").write_text("")
    assert find("opendive", tmp_path).repository == "BOT-HARI-01/opendive"
    assert find("opendive", tmp_path / "elsewhere").repository == "elreco/opendive"
    with pytest.raises(Problem, match="I can connect freefall"):
        find("skyfall", tmp_path)


def test_settings_keep_what_is_there(home):
    file = home / ".config/freefall/config.toml"
    file.parent.mkdir(parents=True)
    old = '# mine\ndecider = "openai"\n\n[base_urls]\ngoogle = "https://a.example"\n\n[voice]\non = true\n'
    file.write_text(old)
    said = connect(find("freefall", home), AWAY, home)
    connect(find("freefall", home), AWAY, home)
    assert "left its safety check as it is" in said and "--offline-check" in said
    assert tomllib.loads(file.read_text()) == {
        "provider": "openai-realtime:qwen3.5-9b",
        "decider": "openai",
        "live_provider": "openai-realtime:qwen3.5-9b",
        "base_urls": {"google": "https://a.example", "openai": "https://live.example.com/v1"},
        "voice": {"on": True},
    }
    assert file.read_text().startswith("# mine\n")
    assert file.with_name("config.toml.before-openpersist").read_text() == old


def test_what_finds_things_for_freefall_is_theirs_to_choose(tmp_path, home):
    for place in ("live/openai.py", "providers/openai_realtime.py"):
        (tmp_path / "src/freefall" / place).parent.mkdir(parents=True)
        (tmp_path / "src/freefall" / place).write_text(FREEFALL)
    file = home / ".config/freefall/config.toml"
    file.parent.mkdir(parents=True)
    ours = 'grounder = "openai-realtime:gemma-4-12b"'
    for theirs, then in (
        ("", ours),  # Freefall would send its pictures to Google
        ('grounder = "openai-realtime:another"', ours),
        ('grounder = ""', 'grounder = ""'),  # only the names that apps give their buttons
        ('grounder = "gemini-computer-use:a"', 'grounder = "gemini-computer-use:a"'),
        ('grounder = "openai-compatible:a"', 'grounder = "openai-compatible:a"'),
    ):
        file.write_text(theirs + "\n")
        connect(find("freefall", tmp_path), HERE, tmp_path)
        assert then in file.read_text().splitlines()


@pytest.mark.parametrize("name", ["freefall", "stardive", "anil-open-skydive", "echo"])
def test_a_safety_check_changes_only_when_its_owner_says_so(name, monkeypatch, capsys):
    agent = next(a for a in agents.AGENTS if a.name == name)
    assert not any("decider" in value for value in agent.values)
    assert (agents.wants_offline(agent, True), agents.wants_offline(agent, False)) == (True, False)
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: False))
    assert not agents.wants_offline(agent, None)  # nobody is there to ask
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    for answer, wanted in (("y", True), ("", False)):
        monkeypatch.setattr("builtins.input", lambda _, answer=answer: answer)
        assert agents.wants_offline(agent, None) is wanted
    assert "safety check" in capsys.readouterr().out


def test_settings_written_in_another_way_are_left_alone(home):
    file = home / ".config/freefall/config.toml"
    file.parent.mkdir(parents=True)
    old = 'base_urls = { google = "https://a.example" }\n'
    file.write_text(old)
    with pytest.raises(Problem, match="Set these in it yourself"):
        connect(find("freefall", home), AWAY, home)
    assert file.read_text() == old


def test_a_new_settings_file_is_whole(home):
    connect(find("deskdive", home), HERE, home)
    settings = tomllib.loads((home / ".config/deskdive/deskdive.toml").read_text())
    assert settings["routing"] == {"brain": "openpersist", "speech": "passthrough"}
    assert settings["providers"]["openpersist"]["endpoint"] == "ws://127.0.0.1:8080/v1"


def test_a_setting_goes_into_its_table():
    assert setting("a = 1\n\n[t]\nb = 1\n", "", "c", "x") == 'a = 1\nc = "x"\n\n[t]\nb = 1\n'
    assert setting("[t] # here\nb = 1", "t", "b", "x") == '[t] # here\nb = "x"\n'


def test_the_key_is_named_and_never_shown(opensky, monkeypatch):
    monkeypatch.setenv("OPENPERSIST_KEY", "op_secret")
    agent = find("opensky", opensky)
    assert "op_secret" not in connect(agent, AWAY, opensky)
    assert starting(agent, True, windows=False) == 'OPENAI_API_KEY="$OPENPERSIST_KEY" npm start'
    assert starting(agent, True, windows=True) == "$env:OPENAI_API_KEY = $env:OPENPERSIST_KEY; npm start"
    assert starting(agent, False, windows=True) == '$env:OPENAI_API_KEY = "none"; npm start'


@pytest.fixture
def server():
    class Answers(BaseHTTPRequestHandler):
        def do_GET(self):
            allowed = self.headers["Authorization"] == "Bearer good"
            self.send_response(200 if allowed else 401)
            self.end_headers()
            models = [
                {"id": "sees", "input_modalities": ["text", "image"], "tools": True},
                {"id": "all", "input_modalities": ["text", "image", "audio"], "tools": True},
            ]
            self.wfile.write(json.dumps({"data": models}).encode())

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Answers)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"ws://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_the_server_says_which_model(server):
    assert ask(server, "good", "") == Server(server, "all")
    assert ask(f"{server}/v1/", "good", "sees").model == "sees"
    with pytest.raises(Problem, match="It has sees, all"):
        ask(server, "good", "none")
    with pytest.raises(Problem, match="did not take the key"):
        ask(server, "bad", "")


def test_a_wrong_address_is_explained():
    with pytest.raises(Problem, match="openpersist up"):
        ask("ws://127.0.0.1:9", "", "")
    with pytest.raises(Problem, match="wss://"):
        ask("ws://live.example.com", "key", "")
    with pytest.raises(Problem, match="is not an address"):
        ask("live.example.com", "", "")


def test_the_guide_has_every_agent_as_it_is_connected():
    parts = (DOCS / "agents.md").read_text(encoding="utf-8").split("\n## ")
    for agent in agents.AGENTS:
        [part] = [p for p in parts if f"github.com/{agent.repository}" in p and "openpersist connect" in p]
        assert f"openpersist connect {agent.name}\n" in part
        for command in agent.build:
            assert HERE.fill(command) in part, (agent.repository, command)


def test_freefall_on_a_mac_gets_its_own_setting(home, monkeypatch):
    ran = []
    monkeypatch.setattr(agents.sys, "platform", "darwin")
    monkeypatch.setattr(subprocess, "run", lambda command, **_: ran.append(command))
    connect(find("freefall", home), AWAY, home)
    assert ran == [["defaults", "write", "ai.freefall.app", "liveProvider", "openai-realtime:qwen3.5-9b"]]


FREEFALL = """
url = self.base_url.replace("https://", "wss://", 1)
connect(
    url,
    ssl=ssl.create_default_context(cafile=certifi.where()),
)
session = {
    "instructions": system,
    "tools": [
        {"name": t.name}
        for t in tools
    ],
}
"""


def test_an_agent_that_takes_an_address_here_by_itself_keeps_its_own_way(tmp_path, home):
    """StarDive does since 1a36bd1."""
    file = tmp_path / "src/freefall/live/openai.py"
    file.parent.mkdir(parents=True)
    own = FREEFALL.replace(
        'self.base_url.replace("https://", "wss://", 1)', "_validated_ws_url(self.base_url, self.model)"
    )
    own = own.replace("where()),", 'where()) if url.startswith("wss://") else None,')
    file.write_text(own)
    for _ in range(2):
        connect(find("stardive", tmp_path), HERE, tmp_path)
        text = file.read_text()
        assert text == own


@pytest.mark.parametrize("end", ["\n", "\r\n"])  # git on Windows makes the second of the first
def test_with_the_offline_check_freefall_goes_without_one_that_always_says_yes(tmp_path, home, end):
    """With its offline decider, `check` answers every question about the screen with yes."""
    file = tmp_path / "src/freefall/live/openai.py"
    file.parent.mkdir(parents=True)
    file.write_bytes(FREEFALL.replace("\n", end).encode())
    for _ in range(2):
        said = connect(find("freefall", tmp_path), HERE, tmp_path, offline=True)
        assert "turned on its offline safety check" in said and "took out its `check` tool" in said
        assert file.read_bytes().count(end.encode()) == FREEFALL.count("\n")
        text = file.read_text()
        tools = [SimpleNamespace(name="act"), SimpleNamespace(name="check")]
        given = {
            "system": "Tools:\n- act(lines): run\n- check(question): yes/no\n- say(text)",
            "tools": tools,
        }
        exec(text[text.index("session") :], given)  # noqa: S102
        assert given["session"] == {
            "instructions": "Tools:\n- act(lines): run\n- say(text)",
            "tools": [{"name": "act"}],
        }


@pytest.fixture
def terppilot(tmp_path):
    folder = tmp_path / "TerpPilot"
    (folder / "src").mkdir(parents=True)
    (folder / "src/brain.py").write_text(BRAIN, encoding="utf-8")
    return folder


BRAIN = """def made(m, system, web):
    use = m["use"]
    plans = use == "local" and "⟦" in system
    return "its own"
"""


def test_terppilot_gets_a_brain_of_ours(terppilot, home):
    for server in (HERE, AWAY):
        connect(find("terppilot", terppilot), server, terppilot)
    assert "class LiveBrain" in (terppilot / "src/openpersist_brain.py").read_text(encoding="utf-8")
    brain = tomllib.loads((terppilot / "data/setup.toml").read_text())["brain"]
    assert (brain["use"], brain["model"], brain["sees"]) == ("local", "qwen3.5-9b", True)
    assert brain["address"] == brain["extra"]["openpersist"] == "https://live.example.com/v1"
    text = (terppilot / "src/brain.py").read_text(encoding="utf-8")
    assert text.count("LiveBrain(") == 1
    given = {}
    exec(text, given)  # noqa: S102
    assert given["made"](brain | {"address": "http://127.0.0.1:11434/v1"}, "", False) == "its own"
    assert not list(home.iterdir())


def test_terppilot_keeps_the_voice_that_was_chosen(terppilot):
    voice = lambda: tomllib.loads(file.read_text())["voice"]["use"]
    file = terppilot / "data/setup.toml"
    connect(find("terppilot", terppilot), HERE, terppilot)
    assert voice() == "local"
    file.write_text('[voice]\nuse = "chatgpt"\n')
    connect(find("terppilot", terppilot), HERE, terppilot)
    assert voice() == "chatgpt"


def test_echo_is_connected_where_it_is_installed(tmp_path, home):
    """Its installer keeps the Python package a folder deeper than its repository does."""
    package = tmp_path / "freefall-src/src/freefall"
    for file in ("live/openai.py", "providers/openai_realtime.py", "../../../bridge/bridge.py"):
        (package / file).parent.mkdir(parents=True, exist_ok=True)
        (package / file).write_text("")
    bridge = tmp_path / "bridge/bridge.py"
    bridge.write_text(
        'MODELS = {"haiku": "anthropic:x", "luna": "openai:gpt-6-luna"}\nKEYS = {"luna": ("A", "B")}\n'
    )
    for server in (HERE, AWAY):
        connect(find("echo", tmp_path), server, tmp_path)
    given = {}
    exec(bridge.read_text(), given)  # noqa: S102
    assert given["MODELS"] == {"haiku": "anthropic:x", "luna": "openai-realtime:qwen3.5-9b"}
    assert "class OpenAIRealtime" in (package / "providers/openai_realtime.py").read_text()
    assert "class Chat" in (package / "providers/openpersist_chat.py").read_text()
    settings = tomllib.loads((home / ".config/freefall/config.toml").read_text())
    assert (settings["provider"], settings["live_provider"]) == ("openai-realtime:qwen3.5-9b", "local:owl")


def test_openultron_asks_us_first_and_only_once(tmp_path):
    file = tmp_path / "src/ultron/server/pilot_mode.py"
    file.parent.mkdir(parents=True)
    own = "import os\ndef _stream(messages):\n    url, headers, model = b._endpoint(b.BRAIN_MODEL)\n    yield model\n"
    file.write_text(own)
    for server in (HERE, AWAY):
        connect(find("openultron", tmp_path), server, tmp_path)
    text = file.read_text()
    assert text.count("openpersist_chat.stream(") == 1
    assert '"https://live.example.com/v1", "qwen3.5-9b"' in text
    compile(text, "pilot_mode.py", "exec")


def test_dive_makeup_takes_our_address(tmp_path):
    texts = {
        "internal/config/config.go": 'EndpointOpenAIRealtime = "wss://api.openai.com" + OpenAIRealtimePath\n'
        "func VerifyOfficialWSSEndpoint(raw string) error {\n",
        "internal/adapters/realtime/openai/provider.go": 'q.Set("model", model)\n',
    }
    for name, text in texts.items():
        (tmp_path / name).parent.mkdir(parents=True)
        (tmp_path / name).write_text(text)
    for server in (AWAY, HERE):
        connect(find("Dive Makeup", tmp_path), server, tmp_path)
    settings, client = ((tmp_path / name).read_text() for name in texts)
    assert 'EndpointOpenAIRealtime = "ws://127.0.0.1:8080" + ' in settings
    assert settings.count("return nil") == 1
    assert client == 'q.Set("model", "gemma-4-12b")\n'


def test_freefall_is_started_in_a_terminal_where_it_has_no_app(tmp_path, home, monkeypatch):
    file = tmp_path / "src/freefall/live/openai.py"
    file.parent.mkdir(parents=True)
    file.write_text(FREEFALL)
    (tmp_path / "src/freefall/providers").mkdir()
    said = connect(find("freefall", tmp_path), HERE, tmp_path)
    assert "freefall run --live" in said and "make app" not in said
    assert (tmp_path / "src/freefall/providers/openpersist_chat.py").exists()
    monkeypatch.setattr(agents.sys, "platform", "darwin")
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: None)
    assert "make app" in connect(find("freefall", tmp_path), HERE, tmp_path)


# What each of these agents asks its model with, as far as `connect` changes it.
ASKING = {
    "wingsuit": {"Sources/LLM.swift": "try await URLSession.shared.data(for: r)\n"},
    "open-voice-cursor": {
        "Sources/Providers/Transport/HTTP.swift": "URLSession(configuration: configuration, delegate: RedirectBlocker(), delegateQueue: nil)\n"
    },
    "airglide": {
        "Sources/Airglide/Client.swift": "static let network = URLSession(configuration: .ephemeral, delegate: Policy())\n"
    },
    "benson": {
        "Sources/Jarvis/Brain/LLMTypes.swift": "URLSession(configuration: cfg, delegate: self, delegateQueue: nil)\n"
        "URLSession(configuration: cfg, delegate: sharedDelegate, delegateQueue: nil)\n"
    },
    "glide": {
        "Sources/GlideCore/HTTPModelSession.swift": "URLSession(configuration: configuration, "
        "delegate: HTTPRedirectGuard.shared, delegateQueue: nil)\n"
    },
    "openskydive-nafis": {
        "Sources/OpenSkydive/Planning.swift": '? "https://a.example/v1/chat/completions"\n'
        ': "https://b.example/v1/chat/completions"\nURLSession(configuration: config, delegate: Network(), delegateQueue: nil)\n'
    },
    "notchling": {
        "server/llm.ts": "import fs from 'node:fs';\n",
        "config.json": '{"provider": "claude", "local": {\n  "url": "http://localhost:1/v1/",\n  "fast": "a"\n}}',
    },
    "osmodive": {
        "Sources/DiveCore/ServerSession.swift": "        net = URLSession(configuration: configuration, delegate: NoRedirects(), delegateQueue: nil)\n"
    },
    "openskydive-ullrai": {
        "Sources/OpenSkydive/OpenRouter.swift": 'URL(string: "https://a.example/api/v1/chat/completions")!\n'
        "URLSession(configuration: config, delegate: NoRedirect(), delegateQueue: nil)\n"
    },
    "cloudglide": {
        "Sources/CloudglideProviders/DirectAPIProviders.swift": "URLSession(configuration: config, delegate: NoRedirectDelegate(), delegateQueue: nil)\n",
        "Sources/CloudglideProviders/STTProviders.swift": 'URL(string: "https://a.example/v1")!,\n    apiKey: key,\n    model: resolvedModel\n'
        'URL(string: "https://a.example/v1")!,\n    apiKey: key,\n    model: env\n',
    },
    "altitude": {"Sources/AltitudeCore/Providers.swift": "try await URLSession.shared.bytes(for: request)\n"},
    "mindsurf": {
        "Sources/Jarvis/Brain/LLMTypes.swift": "URLSession(configuration: cfg, delegate: self, delegateQueue: nil)\n"
        "URLSession(configuration: cfg, delegate: sharedDelegate, delegateQueue: nil)\n"
    },
    "kelpie": {"packages/core/src/models/chat.ts": "import { apiUrl } from '@kelpie/protocol';\n"},
    "bungee": {
        "packages/providers/src/shared/http.ts": "import { Agent, fetch as undiciFetch } from 'undici';\n"
    },
    "dsdivex": {"lib/agent.js": "'use strict';\n\nconst fs = require('fs');\n"},
}


# These have a live connection of their own.
LIVE = {
    "openskydive-rikin": {
        "src/realtime/openai.rs": 'pub const DEFAULT_MODEL: &str = "a";\nconst URL: &str = "wss://a.example/v1/realtime";\n'
    },
    "airflow": {
        "runtime/realtime/openai.py": 'ENDPOINT_URL = "wss://a.example/v1/realtime"\n',
        "data/realtimeopenai.yaml": "# model: is below\nmodel: a\nvoice: b\n",
        "runtime/realtime/openaiwire.py": 'TRANSCRIPT = (\n    "response.audio_transcript.delta",\n)\n',
    },
    "tiptour": {
        "TipTour/Voice/LiveVoiceClient.swift": '? "wss://a.example/v1/realtime?model=\\(provider.modelID)"\n'
    },
}


def written(folder, files, newline):
    for file, text in files.items():
        (folder / file).parent.mkdir(parents=True, exist_ok=True)
        (folder / file).write_text(text, newline=newline)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("name", LIVE)
def test_an_agent_with_a_live_connection_gets_our_address_and_model(tmp_path, name, newline):
    written(tmp_path, LIVE[name], newline)
    agent = find(name, tmp_path)
    connect(agent, HERE, tmp_path)
    once = {file: (tmp_path / file).read_text() for file in LIVE[name]}
    connect(agent, HERE, tmp_path)
    assert once == {file: (tmp_path / file).read_text() for file in LIVE[name]}
    text = "".join(once.values())
    assert "ws://127.0.0.1:8080/v1/realtime" in text
    assert "gemma-4-12b" in text
    assert "a.example" not in text


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("name", ASKING)
def test_an_agent_that_only_asks_gets_a_live_connection(tmp_path, name, newline):
    written(tmp_path, ASKING[name], newline)
    agent = find(name, tmp_path)
    connect(agent, HERE, tmp_path)
    once = {file: (tmp_path / file).read_text() for file in ASKING[name]}
    connect(agent, HERE, tmp_path)
    for file, text in once.items():
        assert text != ASKING[name][file]
        assert text.count("\n") == (tmp_path / file).read_text().count("\n")
        assert text == (tmp_path / file).read_text()
    [(_, ours)] = agent.adds
    added = (tmp_path / ours).read_text()
    assert "ws://127.0.0.1:8080/v1/realtime?model=gemma-4-12b" in added
    assert "<WS>" not in added


PYTHON = {
    "nanoskydive": {
        "nano.py": "url = os.environ.get('NANOSKYDIVE_BASE_URL') or 'https://a.example/v1'\n"
        "class Model:\n    def stream(self):\n        vendor = {}\n"
        "ap.add_argument('--instruct', default='a')\nap.add_argument('--decide', default='a')\n",
        "pyproject.toml": 'dependencies = [\n  "pillow>=11",\n]\n',
    },
    "opensky-abhishek": {
        "src/opensky/llm.py": "def make_client(cfg):\n    from opensky.api_client import connect\n",
        "pyproject.toml": 'dependencies = [\n  "openai>=1.40",\n]\n',
    },
    "openskydive-steelman": {
        "src/open_skydive/agent/model.py": "    async def _attempt(self, body, on_text: TextHandler | None) -> Any:\n"
        '        headers = {"Authorization": self._key}\n',
        "pyproject.toml": 'dependencies = [\n    "httpx>=0.27,<1",\n]\n',
    },
}


@pytest.mark.parametrize("newline", ["\n", "\r\n"])  # Git on Windows writes the second
@pytest.mark.parametrize("name", PYTHON)
def test_an_agent_in_python_gets_a_live_connection_and_what_it_needs(tmp_path, name, newline):
    for file, text in PYTHON[name].items():
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).write_text(text, newline=newline)
    agent = find(name, tmp_path)
    said = connect(agent, HERE, tmp_path)
    once = {file: file.read_text() for file in tmp_path.rglob("*.*") if file.is_file()}
    assert len(once) == len(PYTHON[name]) + len(agent.adds)
    connect(agent, HERE, tmp_path)
    for file, text in once.items():
        assert text == file.read_text()
        assert "<HTTP>" not in text and "<MODEL>" not in text
    assert any('"websockets>=15"' in text for text in once.values())
    assert "<" not in said
    assert all(f"added {Path(place)}" in said for _, place in agent.adds)


# These ask with a client that we give a live connection, which takes several files.
CLIENTS = {
    "oma-use": {
        "lib/oma_use_cdp_live.py": "    def _post_chat(self, body):\n"
        "        scheme, host, port, path = self._parse_url(self.base_url)\n        payload = json.dumps(body, sort_keys=True)\n"
        "    def _post_chat_stream(self, body, on_delta=None):\n"
        "        scheme, host, port, path = self._parse_url(self.base_url)\n        payload = json.dumps({**body, 'stream': True})\n",
        "install.sh": '\ninstall -m 0755 "$SRC_DIR/lib/oma_use_world.py" "$LIB_DIR/oma_use_world.py"\n',
    },
    "pombagira": {
        "src/pombagira/brain.py": "\nimport httpx\nself.client = httpx.Client(\n    timeout=9,\n)\n",
        "scripts/app-requirements.txt": "a\nhttpx\nb\n",
    },
    "line": {
        "backend/app/llm/openai_compat.py": "\nfrom openai import AsyncOpenAI, BadRequestError\n"
        "from ..config import settings\nAsyncOpenAI(api_key=self._api_key, base_url=self._base_url, timeout=120,\n",
        "backend/requirements.txt": "a\nhttpx>=0.27\nb\n",
    },
    "parachute": {
        "src/parachute/models.py": "\nimport httpx\nself.client = httpx.AsyncClient(timeout=9)\n",
        "pyproject.toml": 'dependencies = ["websockets>=12", "httpx>=0.27"]\n',
    },
    "opendive-sahil": {
        "fastcu/agent/openai_responses.py": "        self.open = opener or urllib.request.urlopen\n",
        "requirements.txt": "a\npyyaml\nb\n",
    },
    "qwendive": {
        "server/gateway.py": "\nfrom PIL import Image\n_http = httpx.AsyncClient(\n    timeout=9,\n)\n",
        "requirements-server.txt": "websockets>=12.0\nb\n",
    },
    "open-skydive": {
        "desktop/chat-vision.mjs": "import { isLoopbackUrl } from '../src/key-detect.mjs'\n"
        "  const url = provider.chatUrl instanceof URL ? provider.chatUrl : new URL(String(provider.chatUrl))\n",
        "desktop/probe.mjs": "import { probeCodex } from './codex-planner.mjs'\n",
    },
    "wingmode": {
        "crates/wingmode-models/src/lib.rs": "\nmod lines;\n",
        "crates/wingmode-models/src/openai_compat.rs": "let resp = http.send().await.map_err(|e| self.network(e))?;\n",
        "crates/wingmode-models/Cargo.toml": "\nanthropic.workspace = true\n",
    },
    "zerodrag": {
        "crates/zerodrag-llm/src/lib.rs": "\npub mod openai_compat;\n",
        "crates/zerodrag-llm/src/openai_compat.rs": "let response = self.http.execute(request).await.map_err(|e| {\n",
        "crates/zerodrag-llm/Cargo.toml": '\nbase64 = "0.22"\n',
    },
    "paraglide": {
        "src/main.rs": "mod llm; // model providers (OpenAI-compatible)\n",
        "src/llm.rs": 'let resp = req(self.http.post(format!("{}/{path}", base_url(vendor)?)).bearer_auth(&key)).send().await?;\n',
        "src/agent/mod.rs": 'const STRONGER: &str = "a:b";\nconst PLANNER: &str = "a:b";\nverify_done(&client, "a", &request)\n',
        "src/agent/understand.rs": 'pub const MODEL: &str = "a:b";\npub const FALLBACK: &str = "a:b";\n',
        "Cargo.toml": '\nanyhow = "1.0.105"\n',
    },
    "nanodive": {
        "src-tauri/src/main.rs": "\nmod models;\n",
        "src-tauri/src/providers.rs": "let res = req.json(&body).send().await.map_err(|e| connect_error(r, e))?;\n",
        "src-tauri/Cargo.toml": '\nserde_json = "1"\n',
    },
    "mikuda": {
        "src/main.rs": "\nmod notes;\n",
        "src/brain/messages.rs": "        request.send(body.as_str())\n",
    },
    "opendive-sourabh": {
        "crates/model/src/lib.rs": "\npub mod ollama;\n",
        "crates/model/src/transport.rs": "        read(request.send(body), url)\n",
        "crates/model/Cargo.toml": '\nureq = "3"\n',
    },
    "spacelaunch": {
        "src/lib.rs": "\npub mod mcp;\n",
        "src/agent.rs": "                request.send(body.to_string())\n",
        "Cargo.toml": '\nureq = "=3.6.0"\n',
    },
    "charlie": {
        "app/src-tauri/src/lib.rs": "\nmod onboarding;\n",
        "app/src-tauri/Cargo.toml": '\nflate2 = "1"\n',
        "app/src-tauri/src/brain/local_tools.rs": "super::before_deadline(deadline, true, request.send());\n",
        "app/src-tauri/src/brain/judge.rs": "let response = request.send().await.map_err(|error|\n",
        "app/src-tauri/src/brain/mod.rs": "let response = request.send().await.map_err(|error| {\n"
        "        .timeout(timeout)\n        .json(&body);\n    let response = request\n        .send()\n"
        '                with_key(http().post(format!("{base}/chat/completions")).json(&body), key.clone(), &base).send()\n'
        "    let response = with_key(request, key, base)\n        .send()\n"
        "    let response = match with_key(request, key, &base).send().await {\n"
        '    let response = match http()\n        .post(format!("{base}/chat/completions"))\n'
        "        .timeout(std::time::Duration::from_secs(5))\n        .json(&body)\n        .send()\n",
    },
}


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("name", CLIENTS)
def test_the_client_of_an_agent_gets_a_live_connection(tmp_path, name, newline):
    written(tmp_path, CLIENTS[name], newline)
    agent = find(name, tmp_path)
    said = connect(agent, HERE, tmp_path)
    for file, text in CLIENTS[name].items():
        now = (tmp_path / file).read_text()
        assert now != text
        assert ".send()" not in now
    for _, ours in agent.adds:
        text = (tmp_path / ours).read_text()
        assert not any(gap in text for gap in ("<WS>", "<HTTP>", "<MODEL>"))
    assert "<" not in said
    once = {file: file.read_bytes() for file in tmp_path.rglob("*") if file.is_file()}
    connect(agent, HERE, tmp_path)
    assert once == {file: file.read_bytes() for file in tmp_path.rglob("*") if file.is_file()}


def test_a_mac_app_gets_its_settings(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(agents.sys, "platform", "darwin")
    monkeypatch.setattr(subprocess, "run", lambda command, **_: ran.append(command[3:]))
    for file, text in ASKING["wingsuit"].items():
        (tmp_path / file).parent.mkdir(parents=True)
        (tmp_path / file).write_text(text)
    connect(find("wingsuit", tmp_path), HERE, tmp_path)
    model = "gemma-4-12b"
    assert ran == [
        ["provider", "custom"],
        ["baseURL", "http://127.0.0.1:8080/v1"],
        ["fastModel", model],
        ["strongModel", model],
    ]
