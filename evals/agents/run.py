"""Runs other people's agents against our session service: connected with `openpersist connect`, their own live
client, our real service, a scripted model, and a real recording of someone speaking. See README.md.

    python run.py FOLDER [agent ...]

FOLDER keeps the agents' repositories and what each run wrote down.
"""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import wave
from array import array
from pathlib import Path

from agents import AGENTS, Agent
from PIL import Image, ImageDraw
from stand import stand

HERE = Path(__file__).parent
PORT = int(os.environ.get("PORT", "9200"))


def quiet(*command, folder=None):
    subprocess.run(command, cwd=folder, check=True, capture_output=True)


def prepare(folder: Path):
    """A picture of a screen, the recording at two rates, a certificate for localhost, and three Node packages."""
    picture = Image.new("RGB", (1280, 800), "white")
    draw = ImageDraw.Draw(picture)
    draw.rectangle((460, 480, 600, 532), fill="blue")
    draw.text((505, 500), "Export", fill="white")
    picture.save(folder / "frame.jpg")
    with wave.open(str(HERE.parent / "speech" / "export.wav")) as file:
        assert (file.getframerate(), file.getnchannels()) == (16_000, 1)
        speech = array("h", file.readframes(file.getnframes()))
    speech += array("h", [0] * 24_000)  # the speaker is silent, so that the end is heard
    (folder / "speech16.pcm").write_bytes(speech.tobytes())
    faster = array("h", (speech[i * 2 // 3] for i in range(len(speech) * 3 // 2)))
    (folder / "speech24.pcm").write_bytes(faster.tobytes())
    if not (folder / "localhost.pem").exists():
        quiet(
            *("openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "30"),
            *("-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost"),
            *("-addext", "basicConstraints=critical,CA:FALSE"),  # some clients take no authority for a server
            *("-keyout", "key.pem", "-out", "certificate.pem"),
            folder=folder,
        )
        both = (folder / "key.pem").read_text() + (folder / "certificate.pem").read_text()
        (folder / "localhost.pem").write_text(both)
    if not (folder / "node_modules" / "@anthropic-ai").exists():
        quiet("npm", "install", "--prefix", str(folder), "ws@8", "tsx@4", "@anthropic-ai/sdk@1")


def fetch(name: str, agent: Agent, folder: Path) -> Path:
    repo = folder / name
    if not repo.exists():
        quiet("git", "clone", f"https://github.com/{agent.repository}", str(repo))
    known = subprocess.run(
        ("git", "cat-file", "-e", agent.commit), check=False, cwd=repo, capture_output=True
    )
    if known.returncode:  # the folder is from before we tested this version
        quiet("git", "fetch", "origin", folder=repo)
    quiet("git", "checkout", "--force", agent.commit, folder=repo)
    if agent.copy_to:
        (repo / agent.copy_to).parent.mkdir(exist_ok=True)
        kind = Path(agent.copy_to).suffix
        shutil.copy(HERE / "drivers" / f"{name}{kind}", repo / agent.copy_to)
    return repo


def install(name: str, agent: Agent, folder: Path) -> Path:
    """Its packages go into a folder of their own, because agents want different versions of the same ones."""
    packages = folder / "packages" / name
    done = packages / "installed"
    if not done.exists() or done.read_text() != " ".join(agent.needs):
        packages.mkdir(parents=True, exist_ok=True)
        if agent.run[0] == "python":
            quiet(sys.executable, "-m", "venv", "--clear", str(packages))
            quiet(str(python(packages)), "-m", "pip", "install", *agent.needs)
        else:
            (packages / "package.json").write_text("{}")
            quiet("npm", "install", "--prefix", str(packages), *agent.needs)
        done.write_text(" ".join(agent.needs))
    return packages


def python(packages: Path) -> Path:
    return packages / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


async def run(*command, folder: Path, env: dict, output):
    done = await asyncio.create_subprocess_exec(
        *command, cwd=folder, env=env, stdout=output, stderr=subprocess.STDOUT
    )
    if await done.wait():
        sys.exit(f"{' '.join(command)} failed. See {output.name}")


def building(command: list[str]) -> list[str]:
    what = command[: command.index("--")] if "--" in command else command
    return [*what, "--no-run"] if "test" in what else ["build" if part == "run" else part for part in what]


async def test(name: str, agent: Agent, folder: Path) -> bool:
    repo = fetch(name, agent, folder) if agent.repository else folder
    packages = install(name, agent, folder) if agent.needs else folder
    drivers = HERE / "drivers"
    command = [part.format(repo=repo, packages=packages, name=name) for part in agent.run]
    if command[0] == "python":
        command[0] = str(python(packages)) if agent.needs else sys.executable
    command = [str(drivers / part) if (drivers / part).is_file() else part for part in command]
    home = folder / "home" / name  # where the agent's settings go
    home.mkdir(parents=True, exist_ok=True)
    certificate = folder / "localhost.pem" if agent.tls else None
    env = {k: v for k, v in os.environ.items() if not k.endswith(("_KEY", "_TOKEN"))} | {
        "OPENPERSIST_SERVER": f"{'wss://localhost' if agent.tls else 'ws://127.0.0.1'}:{PORT}",
        "FILES": str(folder),
        "SETTINGS": str(home / ".config"),
    }
    with (folder / f"{name}.events").open("w") as events, (folder / f"{name}.output").open("w") as output:
        async with stand(agent.answers, PORT, events, folder / "frame-id", certificate) as model:
            if agent.connect:
                await run(
                    *(
                        sys.executable,
                        "-m",
                        "openpersist.main",
                        "connect",
                        agent.connect_as or agent.repository,
                    ),
                    folder=repo,
                    env=env | {"HOME": str(home), "SSL_CERT_FILE": str(folder / "certificate.pem")},
                    output=output,
                )
            if command[0] in ("cargo", "go"):  # built first, so that the time limit is only about the run
                await run(*building(command), folder=folder, env=env, output=output)
            trust = {"SSL_CERT_FILE": str(folder / "certificate.pem")} if agent.tls else {}
            driver = await asyncio.create_subprocess_exec(
                *command, cwd=folder, env=env | trust, stdout=output, stderr=subprocess.STDOUT
            )
            try:
                await asyncio.wait_for(driver.wait(), 60)
            except TimeoutError:
                driver.kill()
                await driver.wait()
            asked = model.asked
    finished = "FINISHED" in (folder / f"{name}.output").read_text()
    works = driver.returncode == 0 and finished and asked >= len(agent.answers)
    refused = [
        json.loads(line[3:])["error"]["message"]
        for line in (folder / f"{name}.events").read_text().splitlines()
        if line.startswith('<< {"type": "error"')
    ]
    print(f"{name:18} {'works' if works else 'FAILS'}  model asked {asked} times, {len(refused)} errors sent")
    for message in dict.fromkeys(refused):
        print(f"{'':18} - {message}")
    return works


async def main():
    folder = Path(sys.argv[1]).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    prepare(folder)
    # One after another: finding speech in sound falls behind on a computer that is busy with something else.
    results = [await test(name, AGENTS[name], folder) for name in sys.argv[2:] or AGENTS]
    sys.exit(not all(results))


if __name__ == "__main__":
    asyncio.run(main())
