"""Builds and runs the live client of Rikinshah787's Open Skydive without the rest of the app, whose windows, sound and
pictures of the screen need many system libraries: its files for that, and openskydive-rikin.rs on top.
"""

import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

repo, files = Path(sys.argv[1]), Path(os.environ["FILES"])
built = files / "built" / "openskydive-rikin"
shutil.rmtree(built / "src", ignore_errors=True)
shutil.copytree(repo / "src" / "realtime", built / "src" / "realtime")
for file in ("config.rs", "redact.rs"):
    shutil.copy(repo / "src" / file, built / "src")
shutil.copy(repo / "Cargo.lock", built)
shutil.copy(Path(__file__).with_suffix(".rs"), built / "src" / "main.rs")
# Its loudspeaker shares a file with what makes sound faster or slower, which the connection needs.
(built / "src" / "realtime" / "player.rs").write_text("")
kept = {"anyhow", "base64", "crossbeam-channel", "dirs", "log", "parking_lot", "serde", "serde_json", "toml"}
manifest = (repo / "Cargo.toml").read_text()
names = tomllib.loads(manifest)["dependencies"].keys() & (
    kept | {"tungstenite", "percent-encoding", "reqwest"}
)
lines = [line for line in manifest.splitlines() if (m := re.match(r"[\w-]+", line)) and m[0] in names]
(built / "Cargo.toml").write_text(
    '[package]\nname = "open-skydive"\nversion = "0.1.0"\nedition = "2024"\n[dependencies]\n'
    + "\n".join(lines)
    + "\n"
)
os.environ["OPENAI_API_KEY"] = "key"
sys.exit(subprocess.run(["cargo", "--quiet", "run"], cwd=built, check=False).returncode)
