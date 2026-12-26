"""The models that openpersist can download, from listed.toml beside this file."""

import tomllib
from pathlib import Path

LISTED: dict[str, dict] = tomllib.loads((Path(__file__).parent / "listed.toml").read_text("utf-8"))
