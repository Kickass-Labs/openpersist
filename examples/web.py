"""A web page that talks to a model: camera, microphone and text in, text and calls to the page's functions out.

    openpersist up --origin http://localhost:8000              # lets this page connect to a server without keys
    python examples/web.py --model gemma-4-12b                 # then open http://localhost:8000

http://localhost:8000/listings shows a function that runs in the background while you go on talking.

With OPENPERSIST_SERVER and OPENPERSIST_KEY set, it uses that server instead, and gives the page short-lived keys.
Your own backend needs to do no more than `access` below, for people who have signed in.
"""

import argparse
import json
import os
import urllib.error
import urllib.request
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).parent.parent
FILES = {
    "/": (ROOT / "examples" / "web.html", "text/html; charset=utf-8"),
    "/listings": (ROOT / "examples" / "listings.html", "text/html; charset=utf-8"),
    "/openpersist.js": (ROOT / "web" / "openpersist.js", "text/javascript"),
}


def access(server: str, key: str, model: str) -> dict:
    """What a page needs to connect. The lasting key stays here."""

    def call(path: str, method: str = "GET") -> dict:
        address = server.replace("ws", "http", 1) + path
        request = urllib.request.Request(address, method=method)
        if key:
            request.add_header("Authorization", f"Bearer {key}")
        with urllib.request.urlopen(request, timeout=10) as answer:
            return json.load(answer)

    models = {m["id"]: m["input_modalities"] for m in call("/v1/models")["data"]}
    model = model or next(iter(models))
    if model not in models:
        raise ValueError(f"name one of the server's models: {', '.join(models)}")
    short = call("/v1/realtime/client_secrets", "POST")["value"] if key else None
    return {"server": server, "model": model, "hears": "audio" in models[model], "key": short}


class Page(BaseHTTPRequestHandler):
    def __init__(self, access, *args):
        self.access = access
        super().__init__(*args)

    def do_GET(self) -> None:
        address = self.path.partition("?")[0]
        if address not in FILES:
            return self.send_error(404)
        path, kind = FILES[address]
        self.answer(200, kind, path.read_bytes())

    def do_POST(self) -> None:
        if self.path != "/access":
            return self.send_error(404)
        # Check here that the visitor has signed in. This example only listens to your own computer.
        try:
            self.answer(200, "application/json", json.dumps(self.access()).encode())
        except (OSError, ValueError) as e:
            why = e.read().decode() if isinstance(e, urllib.error.HTTPError) else str(e)
            self.answer(502, "text/plain", f"The live server did not help: {why.strip()}".encode())

    def answer(self, status: int, kind: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_) -> None:
        pass


def serve(server: str, key: str, model: str, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(
        ("127.0.0.1", port), partial(Page, partial(access, server.rstrip("/"), key, model))
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--server", default=os.environ.get("OPENPERSIST_SERVER", "ws://127.0.0.1:8080"))
    p.add_argument("--model", default="", help="the server's first one if you leave it out")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    print(f"Open http://localhost:{a.port}")
    try:
        serve(a.server, os.environ.get("OPENPERSIST_KEY", ""), a.model, a.port).serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
