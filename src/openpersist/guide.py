"""`openpersist docs` and `openpersist skill`: what a coding agent needs to know, from the installed package itself.

Coding agents read a skill from a folder in the project or in the home folder. Its format is the same for all of
them: https://agentskills.io. Only the folders differ.
"""

import argparse
import os
import re
import sys
from pathlib import Path

PACKED = Path(__file__).parent
REPOSITORY = Path(__file__).parents[2]  # where both are when the package is installed with `pip install -e`
SKILL = Path("skills/openpersist/SKILL.md")
WEB = Path("web/openpersist.js")
LISTED = re.compile(r"^- \[.+?\]\((.+?)\.md\): (.+)$", re.MULTILINE)


def _find(packed: Path, in_repository: Path) -> Path:
    return packed if packed.exists() else in_repository


def pages() -> Path:
    return _find(PACKED / "docs", REPOSITORY / "docs")


def skill() -> Path:
    # Tools such as library-skills look for `.agents/skills` in installed packages.
    return _find(PACKED / ".agents" / SKILL, REPOSITORY / SKILL)


def docs(arguments: list[str]) -> None:
    listed = dict(LISTED.findall((pages() / "README.md").read_text("utf-8")))
    p = argparse.ArgumentParser(
        prog="openpersist docs", description="Read the documentation of this version, as Markdown."
    )
    p.add_argument("page", nargs="?", help=", ".join(listed))
    name = p.parse_args(arguments).page
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows may otherwise pick one that lacks some characters
    if not name:
        width = max(map(len, listed))
        print("\n".join(f"openpersist docs {page:{width}}  {about}" for page, about in listed.items()))
        print(f"\nThe files are in {pages()}")
        return print(f"The client for web pages is {_find(PACKED / WEB, REPOSITORY / WEB)}")
    name = name.removesuffix(".md")
    if name not in listed:
        sys.exit(f"There is no page {name}. The pages are: {', '.join(listed)}")
    print((pages() / f"{name}.md").read_text("utf-8"))


def add_skill(arguments: list[str]) -> None:
    p = argparse.ArgumentParser(
        prog="openpersist skill",
        description="Teach your coding agent to build with openpersist. Run it in your project's folder. "
        "Run it again to update.",
    )
    p.add_argument("--user", action="store_true", help="for all your projects, instead of this one")
    for file in write_skill(Path.home() if p.parse_args(arguments).user else None):
        print(f"wrote {file}")


def write_skill(home: Path | None = None) -> list[Path]:
    """Into the project in the current folder, or for all projects into the home folder."""
    # Claude Code reads only its own folder. Codex, ChatGPT, Gemini, Antigravity and Grok Build share the other one.
    folders = [Path(".agents"), Path(".claude")]
    if home:
        folders = [home / folder for folder in folders]
        hermes = home / ".hermes"
        if sys.platform == "win32":
            hermes = Path(os.environ.get("LOCALAPPDATA") or home / "AppData/Local") / "hermes"
        hermes = Path(os.environ.get("HERMES_HOME") or hermes)
        if hermes.is_dir():  # in a project it reads `.agents`, but not in the home folder
            folders.append(hermes)
    text = skill().read_bytes()
    files = [folder / SKILL for folder in folders]
    for file in files:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(text)
    return files
