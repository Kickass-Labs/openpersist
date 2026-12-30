"""Gives a model a web page and a goal, and carries out what it asks for until it says that it is done.

    pip install openpersist playwright && playwright install chromium
    python examples/browser.py https://en.wikipedia.org "Find out when the first web page went online."

The instructions below and the functions in window.py belong to this example, not to the server. Change them for your agent.
"""

import argparse
import asyncio
import sys

from window import Browser, functions

import openpersist

INSTRUCTIONS = """You see the user's browser window live. Do what they ask with your tools, one step at a time.
If something has to finish first, call keep_watching. When everything is done, say so in one short sentence."""


async def ask(label: str) -> bool:
    answer = await asyncio.to_thread(input, f'The model wants to press "{label}". Allow it? [y/N] ')
    return answer.strip().lower() in ("y", "yes")


async def run(a, approve=ask) -> None:
    async with (
        Browser(a.url, headless=a.headless, record_to=a.record) as browser,
        openpersist.connect(
            a.model,
            server=a.server,
            session=a.session,
            instructions=INSTRUCTIONS,
            tools=functions(browser, approve),
        ) as live,
    ):
        print(f"Session {live.id}", flush=True)
        live.watch(browser.picture)
        print(await live.ask(a.goal))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("url", help="the page to open")
    p.add_argument("goal", help="what the model should do there")
    p.add_argument("--server", default="", help="OPENPERSIST_SERVER or this computer, if you leave it out")
    p.add_argument("--model", default="", help="the server's first one, if you leave it out")
    p.add_argument("--record", metavar="FOLDER", help="save a video of the browser window there")
    p.add_argument("--session", default="", metavar="ID", help="go on with an earlier session")
    p.add_argument("--headless", action="store_true")
    try:
        asyncio.run(run(p.parse_args()))
    except openpersist.SessionError as e:
        sys.exit(f"The session ended: {e}")
    except KeyboardInterrupt:
        sys.exit("Stopped.")


if __name__ == "__main__":
    main()
