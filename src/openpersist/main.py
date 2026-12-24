"""The `openpersist` command. `openpersist up` runs a model on this computer; anything else is the browser agent."""

import sys

HELP = """openpersist up           Run a model on this computer, ready for your program.
                         `openpersist up --help` lists the options.

openpersist URL GOAL     Open a web page and let a model do something there.
                         `openpersist URL --help` lists the options. It needs a browser:
                         pip install 'openpersist[browser]' && playwright install chromium"""


def main() -> None:
    if not sys.argv[1:] or sys.argv[1:] in (["-h"], ["--help"], ["help"]):
        return print(HELP)
    if sys.argv[1] != "up":
        from openpersist.client import cli

        return cli.main()
    try:
        from openpersist.server import local
    except ModuleNotFoundError as e:
        sys.exit(f"The server part is missing ({e.name}). Install it with: pip install 'openpersist[server]'")
    local.main(sys.argv[2:])
