"""The real service in its own process, killed again and again while a model calls functions."""

import asyncio
import json
import os
import random
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import openpersist

CRASHES = 8


class CountingModel(BaseHTTPRequestHandler):
    """Calls count(n + 1) after the result n, in vLLM's format."""

    protocol_version = "HTTP/1.1"

    def do_POST(self):
        messages = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"]
        done = [int(m["content"]) for m in messages if m["role"] == "tool"]
        arguments = json.dumps({"number": max(done, default=0) + 1})
        call = {"index": 0, "function": {"name": "count", "arguments": arguments}}
        event = {"choices": [{"delta": {"tool_calls": [call]}}]}
        body = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


async def start(module, env):
    # Not asyncio's own processes, which the loop of these tests lacks on Windows.
    process = await asyncio.to_thread(
        subprocess.Popen, [sys.executable, "-m", module], env=env, stderr=subprocess.PIPE
    )
    while b"ready" not in (line := await asyncio.to_thread(process.stderr.readline)):
        assert line, "the service did not start"
    return process


async def test_every_call_is_carried_out_once_however_often_the_service_is_killed(program):
    model = ThreadingHTTPServer(("127.0.0.1", 0), CountingModel)
    threading.Thread(target=model.serve_forever, daemon=True).start()
    port = random.randrange(20_000, 30_000)
    module, saved = program
    env = (
        os.environ
        | saved
        | {
            "ENGINE_URL": f"http://127.0.0.1:{model.server_port}",
            "MODEL": "test",
            "PORT": str(port),
            "METRICS_PORT": str(port + 10_000),
        }
    )
    counted = []

    async def count(number: int) -> int:
        await asyncio.sleep(random.random() * 0.02)
        counted.append(number)
        return number

    process = await start(module, env)
    try:
        async with openpersist.connect("test", server=f"ws://127.0.0.1:{port}", tools=[count]) as live:
            await live.say("Count.")
            for _ in range(CRASHES):
                await asyncio.sleep(random.uniform(0.1, 0.4))
                process.kill()
                await asyncio.to_thread(process.wait)
                before = len(counted)
                process = await start(module, env)
                async with asyncio.timeout(10):
                    while len(counted) < before + 3:
                        await asyncio.sleep(0.01)
    finally:
        process.kill()
        await asyncio.to_thread(process.wait)
        model.shutdown()
    assert counted == list(range(1, len(counted) + 1))
