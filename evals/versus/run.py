"""Runs the whole comparison on one computer and prints it as a table. See README.md.

    python run.py FOLDER --freefall-python PYTHON --llama-server PROGRAM --weights GGUF --eyes GGUF [--rounds 10]

FOLDER holds two clones, `freefall` as it comes and `freefall-op` after `openpersist connect freefall`, and gets the results.
`--agent opensky` wants `opensky`, `opensky-op` and `node_modules/ws` there too.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
MODEL, METER, OURS = 8201, 8200, 8290
# As `openpersist up` starts it on a card with 16 GB. Freefall alone gets the same server, which is better for it than
# the usual settings, and thinking is off for it too: it can't turn that off by itself here, and would be far slower.
FLAGS = [
    *("--jinja", "--ctx-size", "14336", "--parallel", "2", "--kv-unified", "--cache-ram", "0", "--no-ui"),
    *(
        "--temp",
        "0",
    ),  # for Opensky alone, which leaves it to the server; Freefall alone asks for 0.2, openpersist for 0
    *("--swa-full", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"),
    *("--chat-template-kwargs", '{"enable_thinking":false}'),
]
SIDES = {  # name: (side, options of `openpersist up`)
    "alone": ("alone", None),
    "openpersist": ("openpersist", ["--ahead"]),
    "openpersist without --ahead": ("openpersist", ["--no-ahead"]),
}


def ready(url: str, seconds: float = 180) -> None:
    ends = time.time() + seconds
    while time.time() < ends:
        try:
            urllib.request.urlopen(url, timeout=2).read()
            return
        except OSError:
            time.sleep(0.5)
    sys.exit(f"{url} did not answer")


def warm_up(model: str) -> None:
    """The first answer of a server is slow, whoever asks for it."""
    ask = {"model": model, "max_tokens": 8, "messages": [{"role": "user", "content": "Say hello."}]}
    url = f"http://127.0.0.1:{MODEL}/v1/chat/completions"
    request = urllib.request.Request(url, json.dumps(ask).encode(), {"Content-Type": "application/json"})
    urllib.request.urlopen(request, timeout=180).read()


def table(rows: list[dict]) -> str:
    names = list(dict.fromkeys((r["name"], r["task"]) for r in rows))
    lines = [
        "| | Task | Right | First action, s | Done, s | Tokens read | Tokens written | GPU, s | Too much |"
    ]
    lines.append("|" + " --- |" * 9)
    for name, task in sorted(names, key=lambda n: (n[1], n[0])):
        these = [r for r in rows if (r["name"], r["task"]) == (name, task)]
        good = [r for r in these if r["right"]]

        def middle(what, of=good):
            found = [r[what] for r in of if r[what] is not None]
            return f"{statistics.median(found):.2f}".rstrip("0").rstrip(".") if found else "-"

        lines.append(
            f"| {name} | {task} | {len(good)} of {len(these)} | {middle('first')} | {middle('done')} | {middle('read')} |"
            f" {middle('written')} | {middle('worked')} | {sum(bool(r['too much']) for r in these)} |"
        )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--freefall-python", required=True, help="a Python that has Freefall's packages")
    p.add_argument("--llama-server", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--eyes", required=True)
    p.add_argument("--helper", help="the small model that guesses for it, for both sides")
    p.add_argument("--model", default="gemma-4-12b", help="what to call it")
    p.add_argument("--agent", choices=["freefall", "opensky"], default="freefall")
    p.add_argument("--app", choices=["practice", "jupyterlab"], default="practice")
    p.add_argument("--lab-python", default=sys.executable, help="a Python that has JupyterLab")
    p.add_argument("--browser", default="", help="a Playwright channel such as msedge, or a path")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--tasks", default="search,click,open,menu,answer")
    p.add_argument("--sides", default=",".join(SIDES))
    p.add_argument("--timeout", type=float, default=60)
    p.add_argument("--away", type=float, default=0)
    p.add_argument("--decider", choices=["local", "model"], default="local")
    p.add_argument("--name", default="results")
    a = p.parse_args()
    folder = a.folder.resolve()
    meter, out = folder / f"{a.name}-meter.jsonl", folder / f"{a.name}.jsonl"
    sides = a.sides.split(",")
    started = []

    def start(command, log):
        with open(folder / log, "wb") as file:
            started.append(subprocess.Popen([str(c) for c in command], stdout=file, stderr=subprocess.STDOUT))
        return started[-1]

    server = [
        a.llama_server,
        "-m",
        a.weights,
        "--mmproj",
        a.eyes,
        "--alias",
        a.model,
        "--port",
        MODEL,
        *FLAGS,
        *(["-md", a.helper, "--spec-type", "draft-mtp", "--spec-draft-n-max", "4"] if a.helper else []),
    ]
    try:
        model = start(server, "model.log")
        start([sys.executable, HERE / "meter.py", f"http://127.0.0.1:{MODEL}", METER, meter], "meter.log")
        ready(f"http://127.0.0.1:{MODEL}/health")
        ready(f"http://127.0.0.1:{METER}/health")
        ports = {}
        for n, name in enumerate(sides):
            if (options := SIDES[name][1]) is not None:
                ports[name] = OURS + n
                ours = [
                    "up",
                    "--at",
                    f"http://127.0.0.1:{METER}",
                    "--ears",
                    "none",
                    "--port",
                    ports[name],
                    *options,
                ]
                start(
                    [sys.executable, "-m", "openpersist.main", *ours, "--folder", folder / f"sessions{n}"],
                    f"openpersist{n}.log",
                )
                ready(f"http://127.0.0.1:{ports[name]}/health")
        for n in range(a.rounds):
            if n:  # once a server went wrong in a way that lasted, and every later answer had a wrong form
                model.terminate()
                model.wait()
                model = start(server, f"model{n}.log")
                ready(f"http://127.0.0.1:{MODEL}/health")
            warm_up(a.model)
            turn = n % len(sides)  # the sides take turns, so that a slower minute hits them all
            for name in sides[turn:] + sides[:turn]:
                side = SIDES[name][0]
                clone = folder / (a.agent if side == "alone" else f"{a.agent}-op")
                one = folder / "one.jsonl"
                one.unlink(missing_ok=True)
                program = "with_and_without.py" if a.agent == "freefall" else "opensky.py"
                command = [a.freefall_python, HERE / program, clone, "--side", side]
                command += ["--engine", f"http://127.0.0.1:{METER}", "--meter", meter, "--out", one]
                command += ["--model", a.model]
                command += ["--tasks", a.tasks, "--live", ports.get(name, 0), "--away", a.away]
                if a.agent == "freefall":
                    command += ["--decider", a.decider, "--app", a.app, "--browser", a.browser]
                    command += ["--lab-python", a.lab_python, "--timeout", a.timeout]
                else:
                    command += ["--freefall", folder / "freefall", "--ws", folder / "node_modules/ws"]
                with open(folder / "agent.log", "ab") as log:
                    subprocess.run([str(c) for c in command], stdout=log, stderr=log, check=True)
                with out.open("a", encoding="utf-8") as all_of_them:
                    for line in one.read_text(encoding="utf-8").splitlines():
                        all_of_them.write(json.dumps(json.loads(line) | {"name": name, "round": n}) + "\n")
                print(f"round {n + 1}: {name}", flush=True)
    finally:
        for process in reversed(started):
            process.terminate()
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    text = table(rows)
    (folder / f"{a.name}.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
