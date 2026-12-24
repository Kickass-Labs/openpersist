import argparse
import asyncio
import os
import sys

from websockets.exceptions import InvalidStatus, WebSocketException

from openpersist.client.tools import SOURCE

try:
    from openpersist.client import live
    from openpersist.client.browser import Browser
except ModuleNotFoundError:
    sys.exit(
        f'This command needs a browser: pip install "openpersist[browser] @ {SOURCE}" && playwright install chromium'
    )


async def ask(name: str, arguments: dict, label: str) -> bool:
    answer = await asyncio.to_thread(input, f'The model wants to press "{label}". Allow it? [y/N] ')
    return answer.strip().lower() in ("y", "yes")


async def start(a) -> None:
    async with Browser(a.url, record_to=a.record) as browser:
        session = await live.run(
            browser,
            a.goal,
            a.server,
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
        epilog="A server that needs a key reads it from the OPENPERSIST_KEY environment variable.",
    )
    p.add_argument("url", help="the page to open")
    p.add_argument("goal", nargs="?", help="what the model should do there; can be left out with --session")
    p.add_argument("--server", default="ws://127.0.0.1:8080")
    p.add_argument("--model", default="qwen3.5-9b")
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
