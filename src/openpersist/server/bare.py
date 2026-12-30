"""A call that a model wrote as plain text.

Nemotron 3.5 Bolt E4B leaves out the mark before a call behind about every fifth picture: `press{colour:<|"|>blue<|"|>}`.
Its server then takes that for an answer in words, nothing happens, and the model does the same from then on.

Qwen3.8 Flash Next did it in one of 30 sessions, in its own way: `press`, and on the next line `<colour>blue</colour>`.

Qwen4 35B sometimes writes just `keep_watching`, and that would be said aloud.
"""

import json
import re

QUOTE = '<|"|>'
PLAIN = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null")
UNFINISHED = re.compile(r"[-+.\deE]*|[a-z]{1,5}")
KEY = re.compile(r"\w[\w.-]*")
TAG = re.compile(r"<([^<>/\s]+)>\n?(.*?)\n?</\1>\s*", re.DOTALL)
LONGEST = 20_000  # letters


class BareCall:
    """Finds one that an answer begins with, while it is still being written."""

    def __init__(self, tools: dict[str, dict]):
        """The functions by name, each with its parameters."""
        self._starts = [name + "{" for name in tools]
        self._takes = {name: parameters.get("properties") or {} for name, parameters in tools.items()}
        # Only such a name can't be a word that is meant to be said, as "stop" could.
        self._alone = [name for name in tools if "_" in name and not self._takes[name]]
        self._held, self._words = "", False
        self.call: dict | None = None

    def without(self, text: str) -> str:
        """What of it can be passed on. Nothing, as long as it may be a call, and nothing behind one."""
        if self._words:
            return text
        if self.call:
            return ""
        self._held += text
        begun = self._held.removeprefix("call:")
        if "call:".startswith(self._held):
            return ""
        name = next((start[:-1] for start in self._starts if begun.startswith(start)), None)
        if name:
            try:
                given, _ = _read(begun, len(name))
            except IndexError:  # there is more to come
                if len(begun) < LONGEST:
                    return ""
            except ValueError:
                pass
            else:
                self.call = {"name": name, "arguments": json.dumps(given, ensure_ascii=False)}
                return ""
        elif len(begun) < LONGEST and (
            any(start.startswith(begun) for start in self._starts)
            or self._tagged(begun)  # only its end tells whether it is a call
            or any((name + "()").startswith(begun.strip()) for name in self._alone)
        ):
            return ""
        return self.rest()

    def rest(self) -> str:
        """What was held back and is no call. The answer is over then."""
        if not self._words and not self.call:
            begun = self._held.removeprefix("call:")
            self.call = self._from_tags(begun)
            if (name := begun.strip().removesuffix("()")) in self._alone:
                self.call = {"name": name, "arguments": "{}"}
        held, self._held, self._words = self._held, "", not self.call
        return "" if self.call else held

    def _tagged(self, text: str) -> str | None:
        """The function whose name and first argument this begins with, or may still begin with."""
        for name, takes in self._takes.items():
            for start in (f"{name}\n<{key}>" for key in takes):
                if start.startswith(text) or text.startswith(start):
                    return name
        return None

    def _from_tags(self, text: str) -> dict | None:
        name = self._tagged(text)
        given, at = {}, len(name or "") + 1
        while name and (tag := TAG.match(text, at)) and tag[1] in self._takes[name]:
            given[tag[1]], at = _typed(tag[2], self._takes[name][tag[1]]), tag.end()
        if not given or at < len(text):
            return None
        return {"name": name, "arguments": json.dumps(given, ensure_ascii=False)}


def _typed(value: str, schema: object) -> object:
    """Text stays text, and anything else is read as JSON. Whether it fits is checked later, as for every call."""
    if isinstance(schema, dict) and schema.get("type") == "string":
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def _read(text: str, at: int) -> tuple[object, int]:
    """The value that begins there, as Gemma writes it, and where it ends. IndexError if the text ends before it does."""
    if text[at] == "{":
        found, at = {}, at + 1
        while text[at] != "}":
            key = KEY.match(text, at)
            if not key:
                raise ValueError("no name")
            at = key.end()
            if text[at] != ":":
                raise ValueError("no value")
            found[key[0]], at = _read(text, at + 1)
            at = _next(text, at, "}")
        return found, at + 1
    if text[at] == "[":
        items, at = [], at + 1
        while text[at] != "]":
            item, at = _read(text, at)
            items.append(item)
            at = _next(text, at, "]")
        return items, at + 1
    if text.startswith(QUOTE, at):
        end = text.find(QUOTE, at + len(QUOTE))
        if end < 0:
            raise IndexError
        return text[at + len(QUOTE) : end], end + len(QUOTE)
    if QUOTE.startswith(text[at:]):
        raise IndexError
    if UNFINISHED.fullmatch(text, at):
        raise IndexError
    if plain := PLAIN.match(text, at):
        return json.loads(plain[0]), plain.end()
    raise ValueError("no value")


def _next(text: str, at: int, end: str) -> int:
    if text[at] == ",":
        return at + 1
    if text[at] != end:
        raise ValueError("no end")
    return at
