"""Chat completions with functions, over a live session of openpersist. `openpersist connect` puts this file beside
chat.py into agents that ask with OpenAI's Python client. `Client` takes the place of that client.

Such an agent sends the whole conversation with every question. Here a session keeps it: only what is new goes over the
line, and what the agent has dropped is taken out.
"""

import asyncio
import uuid
from types import SimpleNamespace

from .openpersist_chat import LONGEST, Chat, Failed, from_thread

FROM_THE_MODEL = ("assistant", "call", "result")  # what only the model or a call can have put there
SESSIONS = 4  # for each model, before one is used for another conversation
NOTE = 200  # letters: what an agent puts in the place of something old is no longer than this


class Client:
    def __init__(self, address, model, key=""):
        self.chat = SimpleNamespace(completions=self)
        self.session, self.one_at_a_time = Calls(address, model, key), None

    def create(self, messages, tools=(), stream=False, max_tokens=4096, **_):
        chunks = from_thread(self._ask({"messages": messages, "tools": list(tools or ())}, max_tokens))
        return chunks if stream else _whole(chunks)

    async def _ask(self, asked, most):
        # An answer that was given up may still be on its way out when the next question comes.
        self.one_at_a_time = self.one_at_a_time or asyncio.Lock()
        async with self.one_at_a_time:
            answer = self.session.ask(asked, most)
            try:
                async for chunk in answer:
                    yield chunk
            finally:
                await answer.aclose()


_sessions = {}


def free_calls(address, model, key, messages):
    """The free session that holds most of this conversation already."""
    place = address, model, key, asyncio.get_running_loop()  # a connection belongs to one loop
    sessions = _sessions.setdefault(place, [])
    rules, items = _items(messages)

    def kept(session):
        same = session.socket and session.rules and session.rules[0] == rules
        return 1 + len(session._compare(items)[0]) if same else 0

    session = max((s for s in sessions if not s.busy), key=kept, default=None)
    if session is None or (not kept(session) and len(sessions) < SESSIONS):
        sessions.append(session := Calls(address, model, key))
    session.busy = True
    return session


class Calls(Chat):
    """A session that also has functions. What it holds are items: a text, a picture, a call or a result each."""

    async def _agree(self, asked):
        self.asked = asked
        await self._ready()
        rules, items = _items(asked["messages"])
        functions = [{"type": "function", **tool["function"]} for tool in asked["tools"]]
        for function in functions:
            function.pop("strict", None)
        if self.rules != (rules, functions):
            session = {"type": "realtime", "output_modalities": ["text"]}
            await self._send("session.update", session=session | {"instructions": rules, "tools": functions})
            self.rules = rules, functions
        kept, new = self._compare(items)
        gone = [held for i, held in enumerate(self.held) if i not in kept]
        self.held = [held for i, held in enumerate(self.held) if i in kept]
        calls = {held["call"] for held in gone if held["kind"] == "call"}
        for held in gone:
            if not (held["kind"] == "result" and held["call"] in calls):  # that goes with its call
                await self._send("conversation.item.delete", item_id=held["id"])
        for item in new:
            await self._add(item)

    def _compare(self, items, end=None):
        """Which of its items the session can keep, and which are new. New ones can only go to the end."""
        end = len(self.held) if end is None else end
        kept, start, since, at = set(), 0, None, 0
        # `since` is where the agent's shortened texts begin, until something that we hold follows.
        while at < len(items):
            found = next((i for i in range(start, end) if _same(self.held[i], items[at])), None)
            if found is not None:
                if since is not None:
                    short = "\n".join(item["text"] for item in items[since:at])
                    for i in range(start, found):
                        if self.held[i]["kind"] in ("user", "note"):
                            if self.held[i]["text"] not in short:  # it says something else now
                                return self._compare(items, i)
                            kept.add(i)
                since = None
                kept.add(found)
                start = found + 1
            elif self._shortens(items, at, self.held[start:end]):
                since = at if since is None else since
            else:
                break
            at += 1
        calls = {held["call"] for i, held in enumerate(self.held) if i in kept and held["kind"] == "call"}
        kept |= {i for i, held in enumerate(self.held) if held["kind"] == "result" and held["call"] in calls}
        return kept, items[at if since is None else since :]

    def _shortens(self, items, at, held):
        """Agents put a word in the place of an old picture. That is left out if an answer follows that we hold."""
        item = items[at]
        if item["kind"] in ("picture", "call"):
            return False
        if item["kind"] == "result":
            short = any(old["kind"] == "result" and old["call"] == item["call"] for old in self.held)
        else:
            words = item["text"]
            for old in held:
                if old["kind"] == "user":
                    words = words.replace(old["text"], "")
            short = len(words) <= NOTE
        later = [item for item in items[at + 1 :] if item["kind"] in FROM_THE_MODEL]
        return short and any(_same(old, item) for item in later for old in held)

    async def _add(self, item):
        id, kind, text = f"chat_{uuid.uuid4().hex[:20]}", item["kind"], item["text"]
        made_here = {held["call"] for held in self.held if held["kind"] == "call" and "noted" not in held}
        if kind == "result" and item["call"] in made_here:
            sent = {"type": "function_call_output", "call_id": item["call"], "output": text[:LONGEST]}
        else:
            role, type = {"assistant": ("assistant", "output_text"), "user": ("user", "input_text")}.get(
                kind, ("system", "input_text")
            )
            # A session takes no calls that it did not make itself, such as those from before a break.
            if kind == "call":
                text, item = f"You called {item['name']} with {text}", item | {"noted": True}
            elif kind == "result":
                text = f"The result of your call: {text}"
            pieces = [text[i : i + LONGEST] for i in range(0, len(text) or 1, LONGEST)]
            sent = {
                "type": "message",
                "role": role,
                "content": [{"type": type, "text": piece} for piece in pieces],
            }
            if kind == "picture":
                sent |= {"role": "user", "content": [{"type": "input_image", "image_url": text}]}
        self.held.append(item | {"id": id})
        await self._send("conversation.item.create", item=sent | {"id": id})

    async def _answer(self, most):
        asked = f"ask_{uuid.uuid4().hex[:20]}"
        response = self._wanted() | {"max_output_tokens": most}
        self.answering = True
        await self._send("response.create", response=response, frame_after=None, event_id=asked)
        trouble, calls = "", 0
        while self.answering:
            event = await self._event()
            if event["type"] == "response.output_text.delta":
                yield _chunk(content=event["delta"])
            elif event["type"] == "response.function_call_arguments.done" and "tools" in response:
                self.held.pop()
                await self._send("conversation.item.delete", item_id=event["item_id"])
                yield _chunk(content=event["arguments"])
            elif event["type"] == "response.function_call_arguments.done":
                function = SimpleNamespace(name=event["name"], arguments=event["arguments"])
                call = {"index": calls, "id": event["call_id"], "type": "function", "function": function}
                yield _chunk(tool_calls=[SimpleNamespace(**call)])
                calls += 1
            elif event["type"] == "error":
                trouble = event["error"]["message"]
                if event["error"].get("event_id") == asked:
                    self.answering = False
        done = event.get("response", {"status": "failed"})
        self.usage = done.get("usage") or {}
        if done["status"] in ("failed", "cancelled"):
            raise Failed(f"{self.model} gave no answer. {trouble}".strip())
        self.cut = done["status"] == "incomplete"
        yield _chunk("length" if self.cut else "tool_calls" if calls else "stop")

    def _wanted(self):
        """What the agent asked for besides the conversation."""
        form = (self.asked.get("response_format") or {}).get("json_schema")
        if form and not self.rules[1]:
            # The arguments of a call always fit its form.
            answer = {"type": "function", "name": "answer", "parameters": form["schema"]}
            answer["description"] = form.get("description") or "Gives your answer."
            return {"tools": [answer], "tool_choice": {"type": "function", "name": "answer"}}
        choice = self.asked.get("tool_choice") or "auto"
        if isinstance(choice, dict):
            choice = {"type": "function", "name": choice["function"]["name"]}
        wanted = {"tool_choice": choice if self.rules[1] else "none"}
        if self.asked.get("parallel_tool_calls") is False:
            wanted["parallel_tool_calls"] = False
        return wanted

    def _note(self, event):
        if event["type"] == "response.output_text.done":
            self.held.append(_item("assistant", event["text"], id=event["item_id"]))
        elif event["type"] == "response.function_call_arguments.done":
            call = {"call": event["call_id"], "name": event["name"], "id": event["item_id"]}
            self.held.append(_item("call", event["arguments"], **call))


def _chunk(finish=None, content=None, tool_calls=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(index=0, delta=delta, finish_reason=finish)])


def _whole(chunks):
    text, calls, finish = "", [], None
    for chunk in chunks:
        [choice] = chunk.choices
        text += choice.delta.content or ""
        calls += choice.delta.tool_calls or []
        finish = choice.finish_reason
    message = SimpleNamespace(role="assistant", content=text or None, tool_calls=calls or None)
    return SimpleNamespace(choices=[SimpleNamespace(index=0, message=message, finish_reason=finish)])


def _item(kind, text, **more):
    """`text` is also the address of a picture, or the arguments of a call."""
    return {"kind": kind, "text": text, "call": None, **more}


def _same(a, b):
    if a["kind"] != b["kind"] or a["call"] != b["call"]:
        return False
    return a["kind"] == "call" or a["text"].strip() == b["text"].strip()


def _items(messages):
    """The messages as a session keeps them: the rules, then each text, picture, call and result as one item."""
    rules, items = "", []
    for message in messages:
        role, content = message["role"], message.get("content") or ""
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        words = "\n".join(part["text"] for part in parts if part["type"] == "text")
        if role in ("system", "developer"):
            if not rules and not items and len(words) <= LONGEST:
                rules = words
            else:
                items.append(_item("note", words))
        elif role == "tool":
            items.append(_item("result", words, call=message["tool_call_id"]))
        elif role == "assistant":
            if words:
                items.append(_item("assistant", words))
            for call in message.get("tool_calls") or ():
                name, arguments = call["function"]["name"], call["function"]["arguments"]
                items.append(_item("call", arguments, call=call["id"], name=name))
        else:
            for part in parts:
                if part["type"] == "image_url":
                    items.append(_item("picture", part["image_url"]["url"]))
                elif part["text"]:
                    items.append(_item("user", part["text"]))
    return rules, items
