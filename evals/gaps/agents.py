"""How each agent is opened, connected and told to listen."""

import json
import os
import subprocess
import time
from pathlib import Path

from desk import Agent, ready

HERE = Path(__file__).parent.resolve()
PARTS = Path(os.environ.get("PARTS", "/parts"))  # what the agents need beside their code, see README.md
# They answer from 0 to 1000 also when asked for pixels. Freefall knows this of Holo3 and has a setting for the others
GRID = ("holo4", "gemma", "mistral")


def ears(desk, port: int):
    """A server that writes speech down, for agents that want one."""
    python, models = PARTS / "ears" / "bin" / "python", PARTS / "whisper"
    desk.start(python, HERE / "ears.py", port, models, env={"HF_HUB_OFFLINE": "1"}, log="ears")
    ends = time.time() + 60
    while "ready" not in (desk.work / "ears.log").read_text():
        if time.time() > ends:
            raise RuntimeError("the speech model did not start")
        time.sleep(0.3)


class Freefall(Agent):
    """Its own planner and rules, with push to talk. Screen, microphone, clicks, the talk key and its memory of the last
    requests are ours, as its Mac app has them: its Linux client has none yet. Its Live mode, which listens all the time, only knows Gemini Live and OpenAI's Realtime."""

    python = PARTS / "freefall" / "bin" / "python"

    def open(self):
        settings = self.desk.work / ".config" / "freefall" / "config.toml"
        settings.parent.mkdir(parents=True)
        # Left alone it gives up after 10 answers or 2 minutes, before anybody could disturb it
        space = "norm1000" if self.model.startswith(GRID) else "auto"
        limits = "max_turns = 100000\nmax_seconds = 7200\n"
        settings.write_text(f'drive_allowed = true\n{limits}coordinate_space = "{space}"\n')
        self.key = self.desk.work / "talk"  # there while the person holds the talk key
        display = int(self.desk.env["DISPLAY"][1:])
        port, hears = 9700 + display, 9800 + display
        ears(self.desk, hears)
        env = {
            "FREEFALL_WHISPER_LOCAL_BASE_URL": f"http://127.0.0.1:{hears}/v1",
            "PYTHONPATH": str(self.folder / "src"), "PYTHONUNBUFFERED": "1", "TALK": str(self.key),
            "FREEFALL_VLLM_BASE_URL": self.server,
        }  # fmt: skip
        serve = ("-m", "freefall", "serve", "--port", port, "--provider", f"vllm:{self.model}")
        serve += ("--decider", "local", "--stt", "whisper-local", "--stt-language", "en")
        self.desk.start(self.python, *serve, cwd=self.folder, env=env, log="agent")
        self.desk.start(
            self.python, HERE / "freefall_hands.py", f"ws://127.0.0.1:{port}/v1/session", env=env, log="hands"
        )
        log, ends = self.desk.work / "hands.log", time.time() + 60
        while "ready" not in log.read_text():
            if time.time() > ends:
                raise RuntimeError("Freefall did not start")
            time.sleep(0.3)

    def hold(self, down: bool):
        """The talk key. Let go a moment after the last word, as people do."""
        if down:
            self.key.touch()
        else:
            self.key.unlink()
        time.sleep(0.3)


class TerpPilot(Agent):
    """In a call, so that it listens all the time."""

    python = PARTS / "terppilot" / "bin" / "python"

    def terp(self, *words, env):
        self.desk.start(self.python, "-m", "terp", *words, cwd=self.folder, env=env, log="agent")

    def open(self):
        # It takes its own voice out of what it hears. With one device for both, the sound server stands still
        self.desk.run("pactl", "load-module", "module-null-sink", "sink_name=speaker", "rate=48000")
        self.desk.run("pactl", "set-default-sink", "speaker")
        home = self.desk.work / "terp"
        (home / "config").mkdir(parents=True, mode=0o700)
        settings = {
            "ready": True, "brain": "server", "server_address": self.server,
            "server_model": self.model, "server_sees": True, "pictures": True, "speaks": False, "sounds": False, "language": "en",
        }  # fmt: skip
        (home / "config" / "settings.json").write_text(json.dumps(settings))
        env = {
            "TERPPILOT_HOME": str(home),
            "TERPPILOT_MODELS": str(PARTS / "terppilot-models"),
            "PYTHONUNBUFFERED": "1",
        }
        self.terp("start", "--quiet", env=env)
        ends = time.time() + 60
        while time.time() < ends:
            if "Ready" in self.status(env):
                break
            time.sleep(0.5)
        self.env = env

    def status(self, env) -> str:
        command = (self.python, "-m", "terp", "status")
        return subprocess.run(
            command, cwd=self.folder, env=self.desk.env | env, capture_output=True, text=True, check=False
        ).stdout

    def listen(self):
        self.terp("talk", env=self.env)
        ends = time.time() + 30
        while time.time() < ends:
            if "Listening" in self.status(self.env):
                return
            time.sleep(0.5)
        raise RuntimeError("TerpPilot does not listen")


class BuaDive(Agent):
    """Listens all the time."""

    pack = PARTS / "buadive-pack"  # its speech model and the libraries for it, as its installer puts them

    def open(self):
        config = self.desk.work / ".config" / "BUADive-Computer"
        data = self.desk.work / "data" / "BUADive-Computer"
        for folder in (config, data):
            folder.mkdir(parents=True)
        (data / "voice-0.6").symlink_to(self.pack)
        # Its own defaults but for the first six. It throws the file away without a word when one is missing.
        settings = {
            "provider": "open-ai-byok", "model": self.model, "reasoning_effort": "low",
            "byok": {"openai_api_key": "none", "openai_base_url": self.server},
            "voice": {
                "enabled": True, "always_listening": True,
                "transcribe_dll_path": str(self.pack / "libtranscribe.so"),
                "stt_model_path": str(self.pack / "moonshine-streaming-medium-Q8_0.gguf"),
                "vad_model_path": str(self.pack / "silero_vad.onnx"),
                "steer_word_stride": 3, "vad_silence_ms": 780, "n_threads": 4, "use_vulkan": False,
            },
            "max_steps": 0, "animate_cursor": True, "cursor_glide_ms": 180, "dom_event_steering": True,
            "dom_debounce_ms": 85, "human_override_enabled": False,
            "hotkeys": {"toggle_notch": "Alt+Shift+Space", "emergency_stop": "Escape"},
        }  # fmt: skip
        (config / "config.json").write_text(json.dumps(settings))
        # It only knows ALSA, which hands on to the sound server
        (self.desk.work / ".asoundrc").write_text(
            "pcm.!default { type pulse }\nctl.!default { type pulse }\n"
        )
        # Its helpers need the Python that has the system's own packages
        path = f"{PARTS / 'bin'}:{self.desk.env['PATH']}"
        env = {"XDG_DATA_HOME": str(self.desk.work / "data"), "PATH": path}
        self.desk.start(
            self.folder / "target" / "release" / "buadive", "gui", "--background", env=env, log="agent"
        )
        time.sleep(12)


class DeskDive(Agent):
    """Listens all the time. Its speech recognition is a server that the person picks: here the one of Freefall."""

    pack = PARTS / "deskdive"  # its own program, as published

    def open(self):
        settings, port = self.desk.work / "deskdive.toml", 9800 + int(self.desk.env["DISPLAY"][1:])
        settings.write_text(f"""version = 1
[providers.mind]
kind = "openai-compat"
endpoint = "{self.server}"
model = "{self.model}"
api_key_env = "MIND_API_KEY"
[providers.ears]
kind = "openai-transcribe"
endpoint = "http://127.0.0.1:{port}/v1"
model = "whisper-1"
api_key_env = "MIND_API_KEY"
[routing]
speech = "ears"
brain = "mind"
decide = "local"
motor = "direct"
verify = "os"
""")
        (self.desk.work / ".asoundrc").write_text(
            "pcm.!default { type pulse }\nctl.!default { type pulse }\n"
        )
        ears(self.desk, port)
        # Nobody is there to say yes to each click, so it doesn't ask. It ends when what it reads commands from does
        self.desk.start(
            "sh", "-c", 'tail -f /dev/null | "$@"', "sh", self.pack / "deskdive", "--config", settings, "--review-policy", "unattended", "run", "--transcript",
            cwd=self.desk.work, env={"MIND_API_KEY": "none"}, log="agent",
        )  # fmt: skip
        time.sleep(4)


class Opensky(Agent):
    """Listens all the time. Its own whisper-server is for the packaged app, so it gets the ears of the others at that port."""

    title = "^Opensky$"
    page = (140, 116, 1000, 620)
    prefs = {  # noqa: RUF012
        "onboarded": True, "provider": "custom", "model": "gpt-realtime-2.1", "reviewMode": "never", "asksLess": True,
        "localVoice": False, "voice": True, "autoListen": True,
    }  # fmt: skip

    def open(self):
        port, home = 9800 + int(self.desk.env["DISPLAY"][1:]), self.desk.work / "app"
        ears(self.desk, port)
        home.mkdir(exist_ok=True)
        prefs = self.prefs | {"customBaseUrl": self.server, "models": {"custom": self.model}}
        (home / "preferences.json").write_text(json.dumps(prefs))
        env = {"OPENSKY_CUSTOM_BASE_URL": self.server, "OPENSKY_CUSTOM_API_KEY": "none", "OPENSKY_WHISPER_PORT": str(port)}  # fmt: skip
        self.desk.start(
            self.folder / "node_modules/.bin/electron", "--no-sandbox", "--ozone-platform=x11", f"--user-data-dir={home}", ".",
            cwd=self.folder, env=env, log="agent",
        )  # fmt: skip
        self.desk.window(self.title, 60)


class MiniSkydive(Agent):
    """Listens all the time, with its own speech model. Its server and its window, as its start_linux.sh starts them."""

    title = "^MiniSkydive$"
    page = (140, 40, 1000, 490)  # above its bar and what it says
    python = PARTS / "miniskydive" / "bin" / "python"
    thousand = ("gemini", "gemma", "mistral")

    def open(self):
        port = 9700 + int(self.desk.env["DISPLAY"][1:])
        (self.desk.work / ".asoundrc").write_text(
            "pcm.!default { type pulse }\nctl.!default { type pulse }\n"
        )
        env = {
            "SKYDIVE_DS_DIALECT": "deepseek", "SKYDIVE_API_BASE_URL": self.server, "SKYDIVE_MODEL": self.model,
            "SKYDIVE_API_TOKEN": "none", "SKYDIVE_LOCAL_ASR_DIR": str(PARTS / "miniskydive-models" / "sensevoice"),
            "PYTHONPATH": str(self.folder / "src"), "PYTHONUNBUFFERED": "1",
        }  # fmt: skip
        settings = (
            self.desk.work / "config.toml"
        )  # its history goes beside this file, so each session gets its own
        # Its setting for models that answer from 0 to 1000 and not in pixels
        space = "normalized" if self.model.startswith(self.thousand) else "pixel"
        config = (self.folder / "config.toml").read_text()
        settings.write_text(config.replace('coord_space = "pixel"', f'coord_space = "{space}"'))
        serve = ("--config", settings, "--target", "linux", "--live", "--port", port)
        self.desk.start(
            self.python, "-m", "skydive_agent.cli", "serve", *serve, cwd=self.desk.work, env=env, log="brain"
        )
        ready(f"http://127.0.0.1:{port}/health")
        window = (
            self.folder / "linux" / "miniskydive_linux.py",
            "--url",
            f"ws://127.0.0.1:{port}/v1/session",
        )
        self.desk.start(self.python, *window, cwd=self.desk.work, env=env, log="agent")
        self.desk.window(self.title, 60)
        time.sleep(5)


class Kalino(Agent):
    """Listens all the time, with its own speech models. In the terminal: its window needs WebKitGTK and shows the same."""

    page = (140, 90, 1000, 640)
    program = PARTS / "kalino" / "venv" / "bin" / "kalino"

    def open(self):
        # It takes what the computer plays out of what it hears, as TerpPilot does
        self.desk.run("pactl", "load-module", "module-null-sink", "sink_name=speaker", "rate=48000")
        self.desk.run("pactl", "set-default-sink", "speaker")
        env = {
            "KALINO_HOME": str(self.desk.work / "kalino"), "HF_HUB_CACHE": str(PARTS / "kalino" / "hub"),
            "KALINO_LANG": "en", "XDG_SESSION_TYPE": "x11",
        }  # fmt: skip
        # By the name alone it takes Claude for one that needs its own key. The relay and the stand-in don't mind the "here/".
        # The others are not asked to confirm anything either
        self.desk.start(
            self.program, "start", "--server", self.server, "--model", f"here/{self.model}", "--dangerously-skip-approvals", "all",
            env=env, log="agent",
        )  # fmt: skip
        log, ends = self.desk.work / "agent.log", time.time() + 90
        while "just speak" not in log.read_text():
            if time.time() > ends:
                raise RuntimeError(f"Kalino does not listen: {log.read_text()[-300:]}")
            time.sleep(0.5)


AGENTS = {
    "kalino": Kalino,
    "miniskydive": MiniSkydive,
    "opensky": Opensky,
    "freefall": Freefall,
    "terppilot": TerpPilot,
    "buadive": BuaDive,
    "deskdive": DeskDive,
}
__all__ = ["AGENTS", "ready"]
