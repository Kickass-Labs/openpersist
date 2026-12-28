"""A live connection under an agent that asks its model with httpx, or with a client that uses httpx, such as OpenAI's.
`openpersist connect` puts this file into it, beside chat.py and calls.py.

The agent goes on sending chat completions. Those for openpersist go into a session, and never leave as requests of
their own. Everything else goes where it went before.
"""

import json
import time
import uuid
from importlib import import_module

from .openpersist import free_calls
from .openpersist_chat import Failed, from_thread

SERVER = "<HTTP>"
HERE = ("127.0.0.1", "localhost", "[::1]")
MOST = 4096  # tokens in one answer


def live(client):
    """For `mounts` of a client. OpenAI's is one of httpx or of httpx2, and what is ours has to be of the same."""
    names = (kind.__module__.partition(".")[0] for kind in client.__mro__)
    httpx = import_module(next(name for name in names if name.startswith("httpx")))
    url = httpx.URL(SERVER)
    transport = Transport(httpx)
    end = f":{url.port}" if url.port else ""
    hosts = HERE if url.host in ("127.0.0.1", "localhost", "::1") else (url.host,)
    return {f"{url.scheme}://{host}{end}": transport for host in hosts}


class Transport:
    def __init__(self, httpx):
        self.httpx, self.plain, self.plain_async = httpx, None, None
        self.lines = type("Lines", (_Lines, httpx.SyncByteStream), {})
        self.lines_async = type("Lines", (_AsyncLines, httpx.AsyncByteStream), {})

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.aclose()

    def handle_request(self, request):
        if not _ours(request):
            self.plain = self.plain or self.httpx.HTTPTransport()
            return self.plain.handle_request(request)
        asked = json.loads(request.read())
        parts = from_thread(_answer(asked, _key(request)))
        try:
            first = next(parts)  # so that a refusal has its status
            if not asked.get("stream"):
                return self.httpx.Response(200, json=_whole([first, *parts], asked))
        except Failed as e:
            return self._refusal(e)
        return self.httpx.Response(200, headers=EVENTS, stream=self.lines(asked, first, parts, self.httpx))

    async def handle_async_request(self, request):
        if not _ours(request):
            self.plain_async = self.plain_async or self.httpx.AsyncHTTPTransport()
            return await self.plain_async.handle_async_request(request)
        asked = json.loads(await request.aread())
        parts = _answer(asked, _key(request))
        try:
            first = await anext(parts)
            if not asked.get("stream"):
                return self.httpx.Response(200, json=_whole([first] + [part async for part in parts], asked))
        except Failed as e:
            return self._refusal(e)
        stream = self.lines_async(asked, first, parts, self.httpx)
        return self.httpx.Response(200, headers=EVENTS, stream=stream)

    def _refusal(self, error):
        said = {"message": str(error), "type": "server_error"}
        return self.httpx.Response(error.status or 503, json={"error": said})

    def close(self):
        if self.plain:
            self.plain.close()

    async def aclose(self):
        if self.plain_async:
            await self.plain_async.aclose()


EVENTS = {"Content-Type": "text/event-stream"}


class _Lines:
    def __init__(self, asked, first, parts, httpx):
        self.asked, self.first, self.parts, self.httpx = asked, first, parts, httpx

    def __iter__(self):
        line = _writer(self.asked)
        yield line(self.first)
        try:
            for part in self.parts:
                yield line(part)
        except Failed as e:
            raise self.httpx.RemoteProtocolError(str(e)) from e
        yield b"data: [DONE]\n\n"

    def close(self):
        self.parts.close()


class _AsyncLines:
    def __init__(self, asked, first, parts, httpx):
        self.asked, self.first, self.parts, self.httpx = asked, first, parts, httpx

    async def __aiter__(self):
        line = _writer(self.asked)
        yield line(self.first)
        try:
            async for part in self.parts:
                yield line(part)
        except Failed as e:
            raise self.httpx.RemoteProtocolError(str(e)) from e
        yield b"data: [DONE]\n\n"

    async def aclose(self):
        await self.parts.aclose()


def _ours(request):
    return request.method == "POST" and request.url.path.endswith("/chat/completions")


def _key(request):
    return request.headers.get("Authorization", "").removeprefix("Bearer ")


async def _answer(asked, key):
    """The answer in chunks, and what it took in the last one."""
    session = free_calls(f"{SERVER}/v1", asked["model"], key, asked["messages"])
    most = asked.get("max_completion_tokens") or asked.get("max_tokens") or MOST
    answer = session.ask(asked | {"tools": asked.get("tools") or []}, min(most, MOST))
    try:
        async for chunk in answer:
            yield {"choices": [chunk.choices[0]]}
    finally:
        await answer.aclose()
    used = session.usage
    took, wrote = used.get("input_tokens") or 0, used.get("output_tokens") or 0
    cached = (used.get("input_token_details") or {}).get("cached_tokens") or 0
    usage = {"prompt_tokens": took, "completion_tokens": wrote, "total_tokens": took + wrote}
    yield {"choices": [], "usage": usage | {"prompt_tokens_details": {"cached_tokens": cached}}}


def _head(asked, object):
    id = f"chatcmpl-{uuid.uuid4().hex}"
    return {"id": id, "object": object, "created": int(time.time()), "model": asked["model"]}


def _writer(asked):
    head = _head(asked, "chat.completion.chunk")
    usage = (asked.get("stream_options") or {}).get("include_usage")

    def line(part):
        if not part["choices"] and not usage:
            return b""
        return f"data: {json.dumps(head | part, default=vars)}\n\n".encode()

    return line


def _whole(parts, asked):
    message, finish = {"role": "assistant", "content": None}, None
    for part in parts[:-1]:
        [choice] = part["choices"]
        if choice.delta.content:
            message["content"] = (message["content"] or "") + choice.delta.content
        for call in choice.delta.tool_calls or ():
            message.setdefault("tool_calls", []).append(json.loads(json.dumps(call, default=vars)))
        finish = choice.finish_reason
    choices = [{"index": 0, "message": message, "finish_reason": finish}]
    return _head(asked, "chat.completion") | {"choices": choices, "usage": parts[-1]["usage"]}
