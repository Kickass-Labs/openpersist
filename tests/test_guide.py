"""What coding agents get: the skill, and the documentation from the package."""

import asyncio
import itertools
import os
import re
import tomllib
from pathlib import Path
from textwrap import indent

import pytest
from service import serving
from test_conversation import Talker
from test_start import SWITCH, run

import openpersist
from openpersist import guide, main
from openpersist.client.tools import SOURCE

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


def test_what_the_skill_names_is_there():
    pages = re.findall(r"^\| `([\w-]+)` \|", TEXT, re.MULTILINE)
    assert len(pages) > 5
    assert all((ROOT / "docs" / f"{page}.md").exists() for page in pages)
    for file in re.findall(r"raw\.githubusercontent\.com/Kickass-Labs/openpersist/main/([\w/.-]+)", TEXT):
        assert (ROOT / file.replace("PAGE", "start")).exists(), file


def test_nothing_installs_a_name_that_is_not_ours():
    """Not on PyPI yet, so anyone could take it."""
    for page in (SKILL, ROOT / "AGENTS.md", ROOT / "README.md", *(ROOT / "docs").glob("*.md")):
        for line in page.read_text(encoding="utf-8").splitlines():
            if re.search(r"(pip install|uv add|tool install|uvx)\b.*openpersist", line):
                assert SOURCE in line or "Never run" in line, f"{page.name}: {line}"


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
    command(monkeypatch, "skill", "--user")
    assert (home / ".hermes/skills/openpersist/SKILL.md").exists()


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
        assert all(f"COPY {folder} " in text for folder in packed), recipe
