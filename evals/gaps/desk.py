"""A Linux desktop that nobody sees, with a sound card that isn't there."""

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent.resolve()
WIDTH, HEIGHT = 1280, 800
SMALLER = 0.85  # how big a page is drawn: buttons stand further apart, so that the model aims better


class Desk:
    """An X display with one browser window. Everything started on it ends with it."""

    def __init__(self, number: int, work: Path):
        self.work, self.started = work, []
        self.env = {k: v for k, v in os.environ.items() if not k.endswith(("_KEY", "_TOKEN"))}
        self.env |= {"DISPLAY": f":{number}", "HOME": str(work), "XDG_CONFIG_HOME": str(work / ".config")}
        self.env |= {"XCURSOR_THEME": "DMZ-Black", "XCURSOR_SIZE": "32", "NO_AT_BRIDGE": "0"}
        self.env.pop("WAYLAND_DISPLAY", None)
        work.mkdir(parents=True, exist_ok=True)
        for folder in ("run", ".themes", ".config"):
            (work / folder).mkdir(exist_ok=True, mode=0o700)
        # On the container's own disk: `work` can be a folder of Windows, where the sockets of accessibility don't work
        self.env["XDG_RUNTIME_DIR"] = tempfile.mkdtemp()
        shutil.copytree(HERE / "look" / "theme", work / ".themes" / "openpersist", dirs_exist_ok=True)
        # Without -noreset it starts over whenever its last program leaves, and the wallpaper is gone
        screen = ("-screen", "0", f"{WIDTH}x{HEIGHT}x24", "-nolisten", "tcp", "-noreset")
        self.start("Xvfb", f":{number}", *screen)
        time.sleep(1)
        bus = subprocess.check_output(("dbus-daemon", "--session", "--print-address", "--fork"), env=self.env)
        self.env["DBUS_SESSION_BUS_ADDRESS"] = bus.decode().strip()
        # A desktop has this switched on for programs that read what is on the screen. Chrome looks once, when it starts
        switch = ("org.a11y.Bus", "/org/a11y/bus", "org.freedesktop.DBus.Properties.Set")
        self.run("dbus-send", "--session", "--print-reply", f"--dest={switch[0]}", *switch[1:], "string:org.a11y.Status", "string:IsEnabled", "variant:boolean:true")  # fmt: skip
        self.start("openbox", "--config-file", HERE / "look" / "rc.xml")
        self.run("hsetroot", "-add", "#e9e4dc", "-add", "#c9d3e6", "-gradient", "150")
        self.run("xsetroot", "-cursor_name", "left_ptr")
        look = (
            "--shadow-radius",
            "24",
            "--shadow-opacity",
            "0.28",
            "--shadow-offset-x",
            "-24",
            "--shadow-offset-y",
            "-14",
        )
        self.start(
            "picom", "--backend", "xrender", "--config", "/dev/null", "--corner-radius", "14", "-c", *look
        )
        time.sleep(0.5)

    def start(self, *command, env=None, cwd=None, log=None):
        name = log or Path(str(command[0])).name
        with open(self.work / f"{name}.log", "ab") as file:
            process = subprocess.Popen(
                [str(c) for c in command], env=self.env | (env or {}), cwd=cwd, stdout=file, stderr=file, start_new_session=True
            )  # fmt: skip
        self.started.append(process)
        return process

    def run(self, *command) -> str:
        done = subprocess.run(
            [str(c) for c in command], env=self.env, check=False, capture_output=True, text=True
        )
        return done.stdout

    def browse(self, url: str, box: tuple[int, ...]):
        x, y, wide, tall = box
        browser = shutil.which("google-chrome-stable") or os.environ.get("CHROME") or "chromium"
        self.start(
            browser, "--no-sandbox", "--no-first-run", "--no-default-browser-check", "--test-type", "--disable-gpu", "--enable-unsafe-swiftshader", "--hide-scrollbars", f"--force-device-scale-factor={SMALLER}",
            "--force-renderer-accessibility", "--password-store=basic", "--disable-background-networking",
            f"--user-data-dir={self.work / 'browser'}", f"--app={url}", f"--window-position={round(x / SMALLER)},{round(y / SMALLER)}",
            f"--window-size={round(wide / SMALLER)},{round(tall / SMALLER)}", log="browser",
        )  # fmt: skip

    def window(self, title: str, seconds=30) -> str:
        ends = time.time() + seconds
        while time.time() < ends:
            if found := self.run("xdotool", "search", "--onlyvisible", "--name", title).split():
                return found[-1]
            time.sleep(0.3)
        sys.exit(f"No window called {title}. See {self.work}")

    def box(self, window: str) -> tuple[int, ...]:
        shown = dict(
            line.split("=") for line in self.run("xdotool", "getwindowgeometry", "--shell", window).split()
        )
        return tuple(int(shown[k]) for k in ("X", "Y", "WIDTH", "HEIGHT"))

    def close(self):
        for process in reversed(self.started):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        time.sleep(1)
        for process in self.started:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)


class Microphone:
    """A sound card that isn't there. What is played on it is what the agent hears."""

    def __init__(self, desk):
        self.desk = desk
        desk.start("pulseaudio", "-n", "--daemonize=no", "--exit-idle-time=-1", "--disallow-exit",
                   "-L", "module-native-protocol-unix", "-L", "module-null-sink sink_name=person rate=48000",
                   "-L", "module-remap-source master=person.monitor source_name=microphone")  # fmt: skip
        ends = time.time() + 15
        while "microphone" not in desk.run("pactl", "list", "short", "sources"):
            if time.time() > ends:
                sys.exit(f"No sound. See {desk.work}/pulseaudio.log")
            time.sleep(0.2)
        desk.run("pactl", "set-default-source", "microphone")


class Agent:
    title = ""  # of its window
    page = (140, 96, 1000, 640)  # where the browser goes, so that both can be seen

    def __init__(self, desk: Desk, folder: Path, server: str, model: str):
        self.desk, self.folder, self.server, self.model = desk, folder, server, model


def ready(url: str, seconds=60):
    ends = time.time() + seconds
    while time.time() < ends:
        try:
            return urllib.request.urlopen(url, timeout=2).read()
        except OSError:
            time.sleep(0.3)
    sys.exit(f"{url} did not answer")
