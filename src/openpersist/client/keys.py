"""Short-lived keys, which a backend hands to its web pages."""

import json
import os
import urllib.error
import urllib.request

from openpersist.client.session import HERE, SessionError, headers, proxy


def short_key(seconds: int = 60, *, server: str = "", key: str = "") -> str:
    """A key that a web page can connect with for so many seconds, from 10 to 3600. A session that is open stays open.

    Call it in your backend each time a page connects, after you have checked who is asking. `server` and `key` come
    from OPENPERSIST_SERVER and OPENPERSIST_KEY if you leave them out.
    """
    server = (server or os.environ.get("OPENPERSIST_SERVER") or HERE).rstrip("/")
    key = key or os.environ.get("OPENPERSIST_KEY", "")
    if not key:
        raise SessionError("a short-lived key is made from the server's key; set OPENPERSIST_KEY")
    request = urllib.request.Request(
        f"{server.replace('ws', 'http', 1)}/v1/realtime/client_secrets?seconds={seconds}",
        method="POST",
        headers=headers(server, key),
    )
    ways = [] if proxy(server) else [urllib.request.ProxyHandler({})]
    try:
        with urllib.request.build_opener(*ways).open(request, timeout=10) as answer:
            return json.load(answer)["value"]
    except urllib.error.HTTPError as e:
        raise SessionError(e.read().decode(errors="replace").strip() or str(e)) from e
    except OSError as e:
        raise SessionError(f"there is no server at {server}") from e
