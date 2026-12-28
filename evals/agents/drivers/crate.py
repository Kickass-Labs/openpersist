"""Builds and runs the part of an agent in Rust that asks its model, without the rest of the app, whose windows, sound and
pictures of the screen need many system libraries: its own files for that, NAME.rs on top, and its own versions of the
packages that they need.
"""

import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

LIVE = ("openpersist.rs", "openpersist_chat.rs", "openpersist_tls.rs")
AGENTS = {
    "paraglide": (".", ("llm.rs", *LIVE), {"anyhow", "base64", "serde"}),
    "nanodive": ("src-tauri", ("providers.rs", "config.rs", *LIVE), {"base64", "getrandom", "serde"}),
    "mikuda": (".", ("brain/messages.rs", "brain/chat.rs", *LIVE), {"base64", "ureq"}),
    "charlie": (
        "app/src-tauri",
        ("brain/local_tools.rs", "brain/prompt_local.md", "persona/soul.md", "draw/draw_ops.rs", *LIVE),
        {"base64", "serde", "uuid"},
    ),
}
# Only these, from a file that needs all of the app.
TAKEN = {
    "charlie": (
        "brain/mod.rs",
        (
            "Line TURN_DEADLINE_CLOUD TURN_DEADLINE_LOCAL turn_deadline deadline_error before_deadline TEXT_ONLY "
            "text_only_model remember_text_only images_refused strip_images Sse Lines sanitize_say_text "
            "looks_like_markup_or_json_line parse_line reply_lines http is_opencode_go opencode_session_id with_key Refusal "
            "refusal checked redact TASK_PLANNER_SYSTEM plan_compatible"
        ),
    )
}
ALWAYS = {"bytes", "http-body", "reqwest", "rustls", "serde_json", "tungstenite"}


def main():
    repo, name, files = Path(sys.argv[1]), sys.argv[2], Path(os.environ["FILES"])
    folder, sources, needs = AGENTS[name]
    built = files / "built" / name
    shutil.rmtree(built / "src", ignore_errors=True)
    for source in sources:
        (built / "src" / source).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(repo / folder / "src" / source, built / "src" / source)
    if name in TAKEN:
        source, taken = TAKEN[name]
        text = (repo / folder / "src" / source).read_text()
        kinds = r"(?:pub(?:\(\w+\))? )?(?:async )?(?:fn|struct|static|const|impl)"
        parts = [
            part[0]
            for what in taken.split()
            for part in re.finditer(
                rf"(?ms)^(?:#\[[^\n]*\n)*{kinds} {what}\b(?:[^\n]*;\n|.*?^\}}\n|.*?;\n)", text
            )
        ]
        (built / "src/taken.rs").write_text("\n".join(parts))
    shutil.copy((Path(__file__).parent / name).with_suffix(".rs"), built / "src/main.rs")
    manifest = (repo / folder / "Cargo.toml").read_text()
    theirs = tomllib.loads(manifest)
    names = theirs["dependencies"].keys() & (needs | ALWAYS)
    lines = {m[0]: line for line in reversed(manifest.splitlines()) if (m := re.match(r"[\w-]+", line))}
    lines = [lines[name] for name in sorted(names)] + ['tokio = { version = "1", features = ["full"] }']
    edition = theirs["package"]["edition"]
    (built / "Cargo.toml").write_text(
        f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "{edition}"\n[dependencies]\n'
        + "\n".join(lines)
        + "\n"
    )
    sys.exit(subprocess.run(["cargo", "--quiet", "run"], cwd=built, check=False).returncode)


if __name__ == "__main__":
    main()
