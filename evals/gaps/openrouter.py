"""Models at OpenRouter for `run.py --at`, with a limit on what they may cost.

    python openrouter.py --most 60 --spent spent.jsonl
    python run.py freefall --at http://127.0.0.1:8300 --model gemini-3.8-flash

It adds up what OpenRouter says each answer cost, in a file that outlives it, and refuses more once that comes near the
limit. All models are asked not to think, or to think as little as they can. The key comes from OPENROUTER_API_KEY, or
from a proxy that adds it on the way.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    import httpx
except ImportError:  # every.py only wants the names, where the agents run
    httpx = None

MODELS = {
    "claude-haiku-5.5": "anthropic/claude-haiku-5.5",
    "gpt-6-luna": "openai/gpt-6-luna",
    "gemini-3.8-flash": "google/gemini-3.8-flash",
    "deepseek-v4.1-flash": "deepseek/deepseek-v4.1-flash-1214",
    "kimi-k3.2-flash": "moonshotai/kimi-k3.2-flash",
    "glm-5.3-flash": "z-ai/glm-5.3-flash",
    "qwen3.8-flash": "qwen/qwen3.8-flash",
    "inkling-2-small": "thinkingmachines/inkling-2-small",
    "muse-glimmer-1.5": "meta/muse-glimmer-1.5",
    "mistral-5-flash": "mistralai/mistral-5-flash",
    "qwen4-35b-a3b": "qwen/qwen4-35b-a3b",
    "gemma-4-31b": "google/gemma-4-31b-it",
}
# What agents send to a vLLM server and others refuse
OURS = (
    "chat_template_kwargs",
    "mm_processor_kwargs",
    "guided_json",
    "guided_regex",
    "top_k",
    "min_p",
    "reasoning_effort",
    "thinking",
)
# Not to think, or if a model refuses that, as little as it takes
THOUGHT = [{"enabled": False}, {"effort": "minimal"}, {"effort": "low"}]


class Purse:
    def __init__(self, file: Path, most: float):
        self.file, self.most, self.lock = file, most, threading.Lock()
        rows = file.read_text().splitlines() if file.exists() else []
        self.spent = sum(json.loads(row)["cost"] for row in rows)

    def pay(self, **row):
        with self.lock:
            self.spent += row["cost"]
            with self.file.open("a") as out:
                out.write(json.dumps(row) + "\n")


def cost(said: bytes) -> dict | None:
    """The usage in an answer, whether it came in one piece or as events."""
    text = said.decode("utf-8", "replace")
    pieces = [line[6:] for line in text.splitlines() if line.startswith("data: {")] or [text]
    for piece in reversed(pieces):
        try:
            if usage := json.loads(piece).get("usage"):
                return usage
        except (ValueError, AttributeError):
            continue
    return None


def handler(there: httpx.Client, purse: Purse, keep: bool = False):
    thinks = {}  # the place in THOUGHT that each model accepts

    @contextmanager
    def ask(asked):
        name = asked["model"]
        while True:
            at = thinks.get(name, 0)
            body = asked | {"reasoning": THOUGHT[at]}
            with there.stream("POST", "/chat/completions", json=body) as answer:
                refused = answer.status_code == 400 and at + 1 < len(THOUGHT)
                if refused and b"reasoning" in answer.read().lower():
                    thinks[name] = max(at + 1, thinks.get(name, 0))
                    continue
                yield answer
                return

    class Way(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def tell(self, status: int, body: dict):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.tell(200, {"object": "list", "data": [{"id": name, "object": "model"} for name in MODELS]})

        def do_POST(self):
            asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            name = str(asked.get("model")).removeprefix("here/")  # see Kalino in agents.py
            if name not in MODELS or not self.path.endswith("/chat/completions"):
                return self.tell(404, {"error": {"message": f"no {name} at {self.path}"}})
            if purse.spent >= purse.most:
                return self.tell(402, {"error": {"message": f"the limit of ${purse.most} is reached"}})
            for key in OURS:
                asked.pop(key, None)
            asked |= {"model": MODELS[name], "usage": {"include": True}}
            began, said, status, first = time.time(), b"", None, None
            try:
                with ask(asked) as answer:
                    status = answer.status_code
                    self.send_response(status)
                    self.send_header("Content-Type", answer.headers.get("content-type", "application/json"))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    gone = False
                    for some in answer.iter_bytes():
                        first = first or time.time() - began
                        said += some
                        if not gone:
                            try:
                                self.wfile.write(some)
                                self.wfile.flush()
                            except OSError:  # the line was cut. What it costs comes last, so read on
                                gone = True
            except httpx.HTTPError as e:
                if status is None:
                    self.tell(502, {"error": {"message": repr(e)}})
            usage = cost(said) or {}
            row = {"at": began, "model": name, "status": status, "first": first, "took": time.time() - began}
            row |= {"in": usage.get("prompt_tokens"), "out": usage.get("completion_tokens")}
            if status != 200:
                row["error"] = said[:500].decode("utf-8", "replace")
            row["said"] = said[-3000:].decode("utf-8", "replace") if keep else None
            purse.pay(**row, cost=usage.get("cost") or 0)

    return Way


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--port", type=int, default=8300)
    p.add_argument("--most", type=float, required=True, help="US dollars, all runs with this file together")
    p.add_argument("--spent", type=Path, default=Path("spent.jsonl"))
    p.add_argument("--keep", action="store_true", help="also write down the end of each answer")
    p.add_argument("--to", default="https://openrouter.ai/api/v1")
    a = p.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY", "added-on-the-way")
    there = httpx.Client(base_url=a.to, headers={"Authorization": f"Bearer {key}"}, timeout=180)
    ThreadingHTTPServer(("127.0.0.1", a.port), handler(there, Purse(a.spent, a.most), a.keep)).serve_forever()


if __name__ == "__main__":
    main()
