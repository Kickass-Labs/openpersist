"""oma-use's questions about the screen in live sessions of openpersist. `openpersist connect oma-use` puts this file into
oma-use, beside chat.py.

oma-use asks each question from the beginning: its rules, and one message with the page as it is now. A session for each set
of rules keeps those, and only the message is new. Its short commands and its way of carrying them out are its own.
"""

import asyncio
import queue
import time

from oma_use_openpersist_chat import Chat, Failed, _loop_for_threads

_chats = {}


class Question:
    """Stands where oma-use keeps its HTTP connection, because it lets go of a question by shutting that down."""

    def __init__(self):
        self.sock, self.pieces = self, queue.SimpleQueue()

    def shutdown(self, _how):
        self.pieces.put(None)

    close = settimeout = lambda self, *_: None


def _free(client, rules):
    chats = _chats.setdefault((client.base_url, client.model, client.api_key, rules), [])
    chat = next((chat for chat in chats if not chat.busy), None)
    if chat is None:
        chats.append(chat := Chat(client.base_url, client.model, client.api_key))
    chat.busy = True
    return chat


def ask(client, body, on_delta=None):
    """What oma-use's own request gives: the answer, why it ended, and the milliseconds to its end and to its first word."""
    began, first, text = time.monotonic(), 0.0, ""
    messages = body["messages"]
    rules = messages[0]["content"] if messages[0]["role"] == "system" else ""
    question = client._conn = Question()

    async def pass_on():
        chat = _free(client, rules)
        try:
            async for piece in chat.ask(messages, body["max_tokens"]):
                question.pieces.put(piece)
            return chat.cut
        finally:
            chat.busy = False

    answer = asyncio.run_coroutine_threadsafe(pass_on(), _loop_for_threads())
    answer.add_done_callback(lambda _: question.pieces.put(None))
    try:
        for piece in iter(question.pieces.get, None):
            if client._abandoned:
                break
            first = first or _since(began)
            # Part of the answer may have been acted on, so it must not be asked for again
            client._replying = True
            text += piece
            if on_delta is not None:
                on_delta(piece)
        if client._abandoned:
            raise RuntimeError("let go of")
        try:
            cut = answer.result()
        except Failed as error:
            raise RuntimeError(f"HTTP {error.status}: {error}" if error.status else str(error)) from error
    finally:
        answer.cancel()
        client._conn = None
    took = _since(began)
    return text, "length" if cut else "stop", took, first or took


def _since(began):
    return round((time.monotonic() - began) * 1000, 2)
