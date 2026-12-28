import argparse
import asyncio
import os
import sys

from websockets.exceptions import InvalidStatus, WebSocketException

try:
    from openpersist.client import live
    from openpersist.client.browser import Browser
    from openpersist.client.session import HERE
except ModuleNotFoundError:
    sys.exit(
        "This command needs a browser:\n\n"
        'uv tool install "openpersist[browser]" --with-executables-from playwright\n'
        "playwright install chromium\n\n"
        'With pip, the first line is: pip install "openpersist[browser]"'
    )


async def ask(name: str, arguments: dict, label: str) -> bool:
    answer = await asyncio.to_thread(input, f'The model wants to press "{label}". Allow it? [y/N] ')
    return answer.strip().lower() in ("y", "yes")


async def start(a) -> None:
    async with Browser(a.url, record_to=a.record) as browser:
        session = await live.run(
            browser,
            a.goal,
            a.server.rstrip("/"),
            a.model,
            ask,
            lambda text: print(text, flush=True),
            key=os.environ.get("OPENPERSIST_KEY"),
            session=a.session,
        )
        print(f"Done. Session {session}")


def main() -> None:
    p = argparse.ArgumentParser(
        prog="openpersist",
        description="Give a live model a goal and a browser window.",
        epilog="The environment variables OPENPERSIST_SERVER and OPENPERSIST_KEY name the server and the key.",
    )
    p.add_argument("url", help="the page to open")
    p.add_argument("goal", nargs="?", help="what the model should do there; can be left out with --session")
    p.add_argument(
        "--server",
        metavar="URL",
        default=os.environ.get("OPENPERSIST_SERVER") or HERE,
        help=f"its address; OPENPERSIST_SERVER or {HERE}, if you leave it out",
    )
    p.add_argument("--model", default="", help="the server's first one, if you leave it out")
    p.add_argument("--record", metavar="FOLDER", help="save a video of the browser window there")
    p.add_argument("--session", default="", metavar="ID", help="pick up an earlier session where it stopped")
    a = p.parse_args()
    if not a.goal and not a.session:
        p.error("give a goal, or a --session to pick up")
    try:
        asyncio.run(start(a))
    except InvalidStatus as e:
        sys.exit(f"The server refused the session: {(e.response.body or b'').decode().strip() or e}")
    except (OSError, WebSocketException, live.SessionError) as e:
        sys.exit(f"The session ended: {e}")
    except KeyboardInterrupt:
        sys.exit("Stopped.")
