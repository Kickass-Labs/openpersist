"""Runs `looks.py` for several settings of llama.cpp, one server after the other.

    python evals/faster.py --recordings recordings -- path/to/llama-server path/to/model.gguf path/to/mmproj.gguf -ngl 99

Everything that follows the three files goes to each server too.
"""

import argparse
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
FLAGS = [
    "--jinja",
    "--ctx-size",
    "14336",
    "--parallel",
    "2",
    "--kv-unified",
    "--swa-full",
    "--cache-ram",
    "0",
    "--no-ui",
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("server")
    p.add_argument("model")
    p.add_argument("mmproj")
    p.add_argument("--recordings")
    p.add_argument("--sizes", default="280,140,70", help="the most tokens that a picture may take")
    p.add_argument("--many", default="40")
    p.add_argument("--quick", action="store_true", help="leave out the plain way")
    p.add_argument("--port", type=int, default=8106)
    p.add_argument("--save", type=Path, default=Path("looks"), help="a folder for all answers")
    p.add_argument("more", nargs="*")
    a = p.parse_args()
    a.save.mkdir(exist_ok=True)
    url = f"http://127.0.0.1:{a.port}"
    for size in a.sizes.split(","):
        name = f"{Path(a.model).stem}-{size}"
        command = [
            a.server,
            "-m",
            a.model,
            "--mmproj",
            a.mmproj,
            "--host",
            "127.0.0.1",
            "--port",
            str(a.port),
        ]
        command += [*FLAGS, "--image-min-tokens", "40", "--image-max-tokens", size, *a.more]
        with (a.save / f"{name}.log").open("wb") as log:
            server = subprocess.Popen(command, stdout=log, stderr=log)
            try:
                for _ in range(300):
                    if server.poll() is not None:
                        raise SystemExit(f"the server stopped; see {log.name}")
                    try:
                        urllib.request.urlopen(f"{url}/health", timeout=2).read()
                        break
                    except (OSError, urllib.error.URLError):
                        time.sleep(0.5)
                else:
                    raise SystemExit(f"the server isn't ready; see {log.name}")
                for how in ([], ["--fill-in"])[1 if a.quick else 0 :]:
                    called = name + "".join(how).replace("--", "-")
                    looks = [sys.executable, HERE / "looks.py", url, "--name", called, "--many", a.many, *how]
                    looks += ["--save", a.save / f"{called}.jsonl"]
                    looks += ["--recordings", a.recordings] if a.recordings else []
                    subprocess.run([str(part) for part in looks], check=True)
            finally:
                server.terminate()
                server.wait()


if __name__ == "__main__":
    main()
