"""Runs other people's agents against our session service: their own live client, our real service, a scripted
model, and a real recording of someone speaking. See README.md.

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
PORT = 9200


def quiet(*command, folder=None):
    subprocess.run(command, cwd=folder, check=True, capture_output=True)


def prepare(folder: Path):
    """A picture of a screen, the recording at two rates, a certificate for localhost, and two Node packages."""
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
            *("-keyout", "key.pem", "-out", "certificate.pem"),
            folder=folder,
        )
        both = (folder / "key.pem").read_text() + (folder / "certificate.pem").read_text()
        (folder / "localhost.pem").write_text(both)
    if not (folder / "node_modules" / "tsx").exists():
        quiet("npm", "install", "--prefix", str(folder), "ws@8", "tsx@4")


def fetch(name: str, agent: Agent, folder: Path) -> Path:
    repo = folder / name
    if not repo.exists():
        quiet("git", "clone", f"https://github.com/{agent.repository}", str(repo))
    quiet("git", "checkout", "--force", agent.commit, folder=repo)
    for name_of_file, old, new in agent.changes:
        file = repo / name_of_file
        text = file.read_text()
        assert text.count(old) == 1, f"{name_of_file} no longer has this once: {old}"
        file.write_text(text.replace(old, new.replace("{server}", f"ws://127.0.0.1:{PORT}")))
    if agent.copy_to:
        (repo / agent.copy_to).parent.mkdir(exist_ok=True)
        shutil.copy(HERE / "drivers" / f"{name}.rs", repo / agent.copy_to)
    return repo


async def test(name: str, agent: Agent, folder: Path) -> bool:
    repo = fetch(name, agent, folder)
    drivers = HERE / "drivers"
    command = [part.format(repo=repo) for part in agent.run]
    if command[0] == "python":
        command[0] = sys.executable
    command = [str(drivers / part) if (drivers / part).is_file() else part for part in command]
    if command[0] == "cargo":  # built first, so that the time limit is only about the run
        what = command[: command.index("--")] if "--" in command else command
        build = (
            [*what, "--no-run"] if "test" in what else ["build" if part == "run" else part for part in what]
        )
        await asyncio.to_thread(subprocess.run, build, check=True)
    where = {
        "ADDRESS": f"{'wss://localhost' if agent.tls else 'ws://127.0.0.1'}:{PORT}/v1",
        "FILES": str(folder),
    }
    env = {k: v for k, v in os.environ.items() if not k.endswith(("_KEY", "_TOKEN"))} | where
    certificate = folder / "localhost.pem" if agent.tls else None
    with (folder / f"{name}.events").open("w") as events, (folder / f"{name}.output").open("w") as output:
        async with stand(agent.answers, PORT, events, folder / "frame-id", certificate) as model:
            driver = await asyncio.create_subprocess_exec(
                *command, cwd=folder, env=env, stdout=output, stderr=subprocess.STDOUT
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
