"""Builds and runs Blueski's live connection for Windows on any computer.

The app needs Windows, its connection does not: this puts the file that makes it, as `openpersist connect` left it, into a
small program of ours, with the few files that it needs.
"""

import os
import subprocess
import sys
from pathlib import Path

NEEDS = """[package]
name = "driver"
version = "0.0.0"
edition = "2021"

[dependencies]
tokio = { version = "1", features = ["full"] }
tokio-util = "0.7"
futures-util = "0.3"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
regex = "1"
url = "2"
base64 = "0.22"
reqwest = { version = "0.12", default-features = false, features = ["rustls-tls-native-roots", "json", "stream"] }
tokio-tungstenite = { version = "0.26", features = ["rustls-tls-native-roots"] }
"""


def main():
    source = Path(sys.argv[1]).resolve() / "windows/src"
    built = Path(os.environ["FILES"]) / "built/blueski-windows"
    (built / "src").mkdir(parents=True, exist_ok=True)
    (built / "Cargo.toml").write_text(NEEDS)
    program = (Path(__file__).parent / "blueski.rs").read_text()
    (built / "src/main.rs").write_text(program.replace("SOURCE", source.as_posix()))
    sys.exit(subprocess.run(["cargo", "run", "--quiet"], cwd=built, check=False).returncode)


if __name__ == "__main__":
    main()
