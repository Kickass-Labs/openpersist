"""The `openpersist` command: `up`, `models`, `connect`, `skill`, `docs`, and otherwise the browser agent."""

import platform
import sys

HELP = """openpersist up           Run a model on this computer, ready for your program.
                         `openpersist up --help` lists the options.

openpersist models       List the models that you can use here, also those in Ollama, LM Studio and vLLM.

openpersist connect AGENT
                         Make an open source agent use it. `openpersist connect --help` lists them.

openpersist skill        Teach your coding agent to build with openpersist. Run it in your project.

openpersist docs         Read the documentation. `openpersist docs python` prints one page.

openpersist URL GOAL     Open a web page and let a model do something there.
                         `openpersist URL --help` lists the options. It needs a browser first:
                         uv tool install "openpersist[browser]" --with-executables-from playwright
                         playwright install chromium"""


def main() -> None:
    if not sys.argv[1:] or sys.argv[1:] in (["-h"], ["--help"], ["help"]):
        return print(HELP)
    if sys.argv[1] == "connect":
        from openpersist import agents

        return agents.main(sys.argv[2:])
    if sys.argv[1] in ("docs", "skill"):
        from openpersist import guide

        return (guide.docs if sys.argv[1] == "docs" else guide.add_skill)(sys.argv[2:])
    if sys.argv[1] not in ("up", "models"):
        from openpersist.client import cli

        return cli.main()
    try:
        from openpersist.server import local
    except ModuleNotFoundError as e:
        if (sys.platform, platform.machine()) == (
            "darwin",
            "x86_64",
        ):  # its speech detector has no version for them
            sys.exit("Macs with an Intel chip are too slow for this.")
        sys.exit(f"The server part is missing ({e.name}). There is none ready-made for this computer.")
    (local.models if sys.argv[1] == "models" else local.main)(sys.argv[2:])


if __name__ == "__main__":
    main()
