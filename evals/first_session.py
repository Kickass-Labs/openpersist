"""How long it takes from nothing to a first answer, step by step, as docs/start.md says it.

    python evals/first_session.py                       the version on PyPI
    python evals/first_session.py --package dist/openpersist-0.15.0-py3-none-any.whl
    python evals/first_session.py -- --model gemma-4-e2b    options for `openpersist up`

Everything goes into a new folder: Python, packages, llama.cpp and models. It is deleted at the end, unless you add
--keep. Nothing that is installed already is used, except uv.
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

START = Path(__file__).parents[1] / "docs" / "start.md"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--package", default="openpersist", help="what to install: a version from PyPI, or a wheel"
    )
    p.add_argument("--python", help="the Python to install it with, if uv should not choose")
    p.add_argument("--port", default="8093")
    p.add_argument("--keep", action="store_true", help="leave the folder with the downloads")
    p.add_argument("--folder", type=Path, help="use this folder again, to time a second start")
    p.add_argument("up", nargs="*", help="options for `openpersist up`, after --")
    a = p.parse_args()

    place = a.folder or Path(tempfile.mkdtemp(prefix="openpersist-first-"))
    place.mkdir(exist_ok=True)
    env = os.environ | {
        "UV_CACHE_DIR": str(place / "uv-cache"),
        "UV_TOOL_DIR": str(place / "tools"),
        "UV_TOOL_BIN_DIR": str(place / "bin"),
        "UV_PYTHON_INSTALL_DIR": str(place / "python"),
        "OPENPERSIST_SERVER": f"ws://127.0.0.1:{a.port}",
        "OPENPERSIST_KEY": "",
        "PYTHONUNBUFFERED": "1",
    }
    steps, begun = {}, time.perf_counter()

    def step(name: str, since: float) -> float:
        now = time.perf_counter()
        steps[name] = round(now - since, 1)
        print(f"[{now - begun:7.1f} s] {name}: {steps[name]} s", flush=True)
        return now

    server = None
    try:
        since = begun
        choice = ["--python", a.python] if a.python else ["--managed-python"]
        subprocess.run(["uv", "tool", "install", *choice, a.package], check=True, env=env)
        since = step("install", since)

        program = place / "bin" / ("openpersist.exe" if platform.system() == "Windows" else "openpersist")
        server = subprocess.Popen(
            [program, "up", "--port", a.port, "--folder", place / "data", *a.up],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        ready = threading.Event()

        def read() -> None:
            for line in server.stdout:
                print(f"[{time.perf_counter() - begun:7.1f} s]   {line.rstrip()}", flush=True)
                if line.startswith("Ready at"):
                    ready.set()
            ready.set()

        threading.Thread(target=read, daemon=True).start()
        ready.wait()
        if server.poll() is not None:
            sys.exit("`openpersist up` stopped.")
        since = step("up until ready", since)

        code = re.findall(r"```python\n(.*?)```", START.read_text(encoding="utf-8"), re.DOTALL)[0]
        first = place / "first.py"
        first.write_text(code, encoding="utf-8")
        for name in ("first.py", "first.py again"):
            done = subprocess.run(
                ["uv", "run", first], check=False, env=env, capture_output=True, text=True, encoding="utf-8"
            )
            print(done.stdout + done.stderr[-2000:] * bool(done.returncode), flush=True)
            if "'kitchen': True" not in done.stdout:
                sys.exit("first.py did not turn on the light.")
            since = step(name, since)
        steps["whole"] = round(sum(steps.values()) - steps["first.py again"], 1)
        data = sum(
            f.stat().st_size
            for f in place.rglob("*")
            if f.is_file() and not f.is_symlink() and f.suffix != ".partly"
        )
        print(
            json.dumps(
                {"system": platform.platform(), "package": a.package, "GB": round(data / 1e9, 2)} | steps
            )
        )
    finally:
        if server and server.poll() is None:
            if (
                platform.system() == "Windows"
            ):  # there, `terminate` leaves the model of older versions running
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(server.pid)], check=False)
            else:
                server.terminate()
            server.wait(30)
        if not a.keep and not a.folder:
            shutil.rmtree(place, ignore_errors=True)


if __name__ == "__main__":
    main()
