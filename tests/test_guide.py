"""What coding agents get: the skill, and the documentation from the package."""

import asyncio
import itertools
import os
import re
import signal
import subprocess
import sys
import tomllib
from pathlib import Path
from textwrap import indent

import pytest
from service import serving
from test_conversation import Talker
from test_start import SWITCH, run

import openpersist
from openpersist import guide, main

ROOT = Path(__file__).parents[1]
SKILL = ROOT / guide.SKILL
TEXT = SKILL.read_text(encoding="utf-8")


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.chdir(tmp_path)
    return home


def command(monkeypatch, *arguments):
    monkeypatch.setattr("sys.argv", ["openpersist", *arguments])
    main.main()


def test_the_skill_keeps_to_the_format():
    """https://agentskills.io/specification, and an agent that shows 1,536 characters of the description."""
    head, body = re.fullmatch(r"---\n(.*?)\n---\n(.*)", TEXT, re.DOTALL).groups()
    fields = dict(line.split(": ", 1) for line in head.splitlines())
    assert fields["name"] == SKILL.parent.name
    assert ": " not in fields["description"] and len(fields["description"]) <= 1024
    assert len(body.splitlines()) < 500


async def test_the_program_in_the_skill_works_as_written(store, entry, tmp_path):
    [program] = re.findall(r"```python\n(.*?)```", TEXT, re.DOTALL)
    door, key = entry
    engine = Talker([[SWITCH]], ["It is on."])
    engine.model = "gemma-4-12b"
    async with serving(engine, store=store, app="", door=door) as url:
        env = os.environ | {"OPENPERSIST_SERVER": url.split("/v1/")[0], "OPENPERSIST_KEY": key or "none"}
        assert await run(program, tmp_path, env) == ["It is on."]


async def test_it_speaks_up_by_itself_as_in_the_guide(store, capsys):
    text = (ROOT / "docs/python.md").read_text(encoding="utf-8")
    watching = re.search(r"```python\n(live\.watch\(camera\).*?)```", text, re.DOTALL)[1]
    program = {}
    exec(f"async def follow(live, camera):\n{indent(watching, '    ')}", program)  # noqa: S102
    screens = itertools.count()
    engine = Talker([], ["Someone is at the door."], [], ["They have left."], [], [], [], [])
    async with (
        serving(engine, store=store, app="") as url,
        openpersist.connect("test", server=url.split("/v1/")[0]) as live,
    ):
        task = asyncio.create_task(program["follow"](live, lambda: b"screen %d" % next(screens)))
        said = ""
        async with asyncio.timeout(10):
            while "left" not in said:
                await asyncio.sleep(0.05)
                said += capsys.readouterr().out
        task.cancel()
    assert said == "Someone is at the door.\nThey have left.\n"


@pytest.mark.skipif(sys.platform == "win32", reason="needs a Unix terminal")
def test_typed_lines_do_not_hold_up_ctrl_c(tmp_path):
    import pty

    text = (ROOT / "docs/python.md").read_text(encoding="utf-8")
    code = re.search(r"```python\n(import asyncio\nimport sys\nimport threading.*?)```", text, re.DOTALL)[1]
    code += """
async def main():
    lines = typed()
    print("ready", flush=True)
    while True:
        print("typed:", await lines.get(), flush=True)

try:
    asyncio.run(main())
except KeyboardInterrupt:
    print("stopped")
"""
    (tmp_path / "program.py").write_text(code, encoding="utf-8")
    ours, theirs = pty.openpty()
    program = subprocess.Popen(
        [sys.executable, tmp_path / "program.py"], stdin=theirs, stdout=subprocess.PIPE, text=True
    )
    try:
        assert program.stdout.readline() == "ready\n"
        os.write(ours, b"who is there?\n")
        assert program.stdout.readline() == "typed: who is there?\n"
        program.send_signal(signal.SIGINT)
        assert program.communicate(timeout=5)[0] == "stopped\n"
        assert program.returncode == 0
    finally:
        program.kill()
        os.close(ours)
        os.close(theirs)


def test_what_the_skill_names_is_there():
    pages = re.findall(r"^\| `([\w-]+)` \|", TEXT, re.MULTILINE)
    assert len(pages) > 5
    assert all((ROOT / "docs" / f"{page}.md").exists() for page in pages)
    for file in re.findall(r"raw\.githubusercontent\.com/Kickass-Labs/openpersist/main/([\w/.-]+)", TEXT):
        assert (ROOT / file.replace("PAGE", "start")).exists(), file


def test_the_skill_goes_where_agents_look(home, monkeypatch, tmp_path):
    for _ in range(2):  # the second time updates it
        command(monkeypatch, "skill")
        for folder in (".agents", ".claude"):
            file = tmp_path / folder / "skills/openpersist/SKILL.md"
            assert file.read_bytes() == SKILL.read_bytes()
            file.write_text("an older one")
    assert not any(home.iterdir())


def test_for_all_projects_it_goes_into_the_home_folder(home, monkeypatch):
    command(monkeypatch, "skill", "--user")
    assert {file.name for file in home.iterdir()} == {".agents", ".claude"}
    (home / ".hermes").mkdir()  # only for those who have it
    monkeypatch.setattr(sys, "platform", "linux")
    command(monkeypatch, "skill", "--user")
    assert (home / ".hermes/skills/openpersist/SKILL.md").exists()
    (home / "Local/hermes").mkdir(parents=True)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(home / "Local"))
    command(monkeypatch, "skill", "--user")
    assert (home / "Local/hermes/skills/openpersist/SKILL.md").exists()


def test_the_documentation_is_printed(capsys, monkeypatch):
    command(monkeypatch, "docs")
    listed = capsys.readouterr().out
    assert "openpersist docs python " in listed and str(guide.pages()) in listed
    assert Path(listed.split("The client for web pages is ")[1].strip()).name == "openpersist.js"
    command(monkeypatch, "docs", "python")
    assert capsys.readouterr().out.startswith("# Python\n")
    with pytest.raises(SystemExit, match="There is no page none"):
        command(monkeypatch, "docs", "none")


def test_the_package_holds_both():
    with open(ROOT / "pyproject.toml", "rb") as file:
        packed = tomllib.load(file)["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    assert packed == {
        "docs": "openpersist/docs",
        "skills": "openpersist/.agents/skills",
        "web": "openpersist/web",
    }
    for recipe in ROOT.glob("**/Dockerfile"):
        text = recipe.read_text(encoding="utf-8")
        if "COPY src " in text:  # it builds the package, and doesn't take it from PyPI
            assert all(f"COPY {folder} " in text for folder in packed), recipe
