"""Our real session service with a scripted model, for one agent to connect to.

A tap between the two writes down every event in both directions, without pictures and sound.
"""

import asyncio
import json
import ssl
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from openpersist.server.app import Service
from openpersist.server.engine import ModelServer, Reply, Usage
from openpersist.server.store import FileStore

SAID = "Press the export button"


class Scripted(ModelServer):
    """Gives its answers in order. An answer is a list of texts, calls and seconds of silence."""

    model, hears = "test", True

    def __init__(self, answers, frame: Path):
        self.answers, self.frame, self.asked = answers, frame, 0

    async def complete(self, messages, max_tokens, customer="", session=""):
        return Reply(SAID)  # what the recording says, written down

    async def stream(
        self,
        messages,
        tools,
        customer="",
        session="",
        *,
        must_call=False,
        max_tokens=None,
        one_call=False,
        **_,
    ):
        answer = self.answers[self.asked] if self.asked < len(self.answers) else ["Done."]
        self.asked += 1
        await asyncio.sleep(0.05)
        for part in answer:
            if isinstance(part, str):
                yield part
            elif isinstance(part, int):
                await asyncio.sleep(part)
            else:
                arguments = json.dumps(part["arguments"])
                if "$FRAME" in arguments:
                    arguments = arguments.replace("$FRAME", self.frame.read_text())
                yield [{"name": part["name"], "arguments": arguments}]
        yield Usage(100, 0, 10)


def short(value):
    if isinstance(value, dict):
        return {k: short(v) for k, v in value.items()}
    if isinstance(value, list):
        return [short(v) for v in value]
    if isinstance(value, str) and len(value) > 200:
        return f"{value[:60]}... ({len(value)} characters)"
    return value


@asynccontextmanager
async def stand(answers, port: int, log, frame: Path, certificate: Path | None = None):
    """Listens on `port`. With a certificate it speaks TLS, for agents that insist on it."""
    model, tls = Scripted(answers, frame), None
    if certificate:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(certificate)

    async def pump(source, target, arrow):
        try:
            async for message in source:
                event = json.loads(message)
                if event.get("type") != "input_audio_buffer.append":
                    print(arrow, json.dumps(short(event)), file=log, flush=True)
                await target.send(message)
        except ConnectionClosed:
            pass
        await target.close()

    with tempfile.TemporaryDirectory() as folder:
        store = FileStore(Path(folder) / "sessions.db")
        await store.open()
        try:
            async with Service([model], store).serve("127.0.0.1", 0) as service:
                inside = service.sockets[0].getsockname()[1]

                async def tap(agent):
                    address = f"ws://127.0.0.1:{inside}{agent.request.path}"
                    asked = agent.request.headers.get_all("OpenAI-Beta")
                    older = [("OpenAI-Beta", value) for value in asked]
                    async with connect(address, max_size=None, additional_headers=older) as session:
                        await asyncio.gather(pump(agent, session, ">>"), pump(session, agent, "<<"))

                async def models(connection, request):
                    """`openpersist connect` asks for these. Everything else is a live connection."""
                    if request.path == "/v1/models":
                        address = f"http://127.0.0.1:{inside}/v1/models"
                        async with httpx.AsyncClient(trust_env=False) as client:
                            return connection.respond(200, (await client.get(address)).text)

                async with serve(tap, "127.0.0.1", port, ssl=tls, max_size=None, process_request=models):
                    yield model
        finally:
            await store.close()


async def main():
    """stand.py PORT ANSWERS.json: keeps a stand up, to point an agent at by hand."""
    answers = json.loads(Path(sys.argv[2]).read_text())
    async with stand(answers, int(sys.argv[1]), sys.stdout, Path("frame-id")):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
