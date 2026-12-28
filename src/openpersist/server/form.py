"""Most of a call is the same each time: the name of the function, those of its arguments, and the marks around them.

A model writes one token after another, but it reads many at once. So once it has written a call to a function, the parts
that are always the same are put into the prompt for it, like the printed text of a form, and it writes only what differs.
Wherever it could have written something else instead, it is asked for that one token first. What it says is therefore what
it would have written by itself.
"""

import json
import re
from dataclasses import dataclass, replace

NUMBER = set("+-.0123456789eE")
SAYS = {"type", "description", "title", "examples", "default"}
KINDS = ("boolean", "integer", "number", "string")
# What stands behind a text. In JSON it would be a quotation mark, and those in the text are changed.
MARK = re.compile(r"\n?<[^<>]+>")


@dataclass(frozen=True)
class Form:
    name: str
    opening: str  # up to the name
    printed: tuple[str, ...]  # from there up to the first value, between two values, and behind the last
    blanks: tuple[tuple[str, str], ...]  # the name and the kind of each value

    @property
    def only_says_what_is_so(self) -> bool:
        """Then a second call to it in the same answer would have nothing to add."""
        return bool(self.blanks) and all(kind == "boolean" for _, kind in self.blanks)

    def ends(self, blank: int) -> str:
        """What stands right behind a text."""
        return MARK.match(self.printed[blank + 1])[0]


class Forms:
    """Those for one set of functions, and whether they are worth it.

    Asking in vain takes about 60 ms on an RTX 4080. So all of the functions must be such that they can have a form: agents
    often have simple ones for waiting, and long ones for what has to be quick. And if a model mostly wants something else
    than one call, such as two of them or words, it is asked in full again."""

    def __init__(self, tools: list[dict]):
        self.made: dict[str, Form | None] = {}  # None: it can't have one, or not yet
        # What stands before the name, by the token that it begins with. Gemma 4 writes an empty thought before a call
        # that follows on a function's result, and none before others. In two parts: a model may write the last bit of it
        # in one token with the name. Qwen has one for "=open" and none for "=switch". Behind a "=" that was put there
        # for it, it switched the light instead of opening an app.
        self.openings: dict[int, tuple[str, str]] = {}
        # What stands before the last mark in an opening, if there is something, and the token of that mark. Gemma's empty
        # thought may end in words as well as in a call, so there it is asked again. Else it would call again and again.
        self.turns: dict[str, tuple[str, int]] = {}
        self.after: dict[str, tuple[str, str]] = {}  # the same by the role of the message before
        self.missing = False  # whether the model just began in another way
        self._plain = [tool["name"] for tool in tools if kinds(tool) == {}]
        self.trust = 3 if all(kinds(tool) is not None for tool in tools) else 0

    @property
    def usable(self) -> bool:
        return bool(self.trust and self.made and all(self.made.values()))

    def add(self, new: Form, start: int, after: str, sure: int, turn: tuple[str, int] = ("", 0)) -> None:
        """`sure` is how much of its opening always ends with a token, whatever function follows."""
        self.after[after] = self.openings.setdefault(start, (new.opening[:sure], new.opening[sure:]))
        if turn[0]:
            self.turns[self.after[after][0]] = turn
        self.made[new.name] = new
        if not new.blanks:  # the others without arguments are written alike
            for name in self._plain:
                if not self.made.get(name):
                    self.made[name] = replace(
                        new, name=name, printed=(new.printed[0].replace(new.name, name),)
                    )

    def used(self, well: bool) -> None:
        self.trust = min(self.trust + 1, 5) if well else self.trust - 1


def kinds(tool: dict) -> dict[str, str] | None:
    """The kind of each argument, or None if a call to it is not always written alike."""
    schema = tool.get("parameters") or {}
    found = {}
    for name, about in (schema.get("properties") or {}).items():
        # A limit, or a list to choose from, is only kept to while the model writes the whole call.
        if not isinstance(about.get("type"), str) or about["type"] not in KINDS or not set(about) <= SAYS:
            return None
        found[name] = about["type"]
    # With arguments that may be left out, what comes next is not certain.
    return found if set(schema.get("required") or ()) == set(found) else None


def form(raw: str, call: dict, tool: dict) -> Form | None:
    """Made from what the model wrote for a call, `raw`, or None if that is not as regular as it has to be."""
    given, blanks = json.loads(call["arguments"]), kinds(tool)
    if blanks is None or call["name"] not in raw:
        return None
    if list(given) not in (
        list(blanks),
        sorted(blanks),
    ):  # Gemma goes by the alphabet. Any other order is a whim
        return None
    blanks = {key: blanks[key] for key in given}
    name = raw.index(call["name"])
    at, printed = name, []
    for key, value in given.items():
        if not isinstance(value, str):
            value = json.dumps(value)
        after = raw.find(key, at if printed else at + len(call["name"]))
        begins = raw.find(value, after + len(key)) if after >= 0 else -1
        if not value or begins < 0 or raw[after + len(key) : begins].strip(" \n\t").isalnum():
            return None
        printed.append(raw[at:begins])
        at = begins + len(value)
        if blanks[key] == "string" and not MARK.match(raw, at):
            return None
    if blanks and not raw[at:]:  # the last value would have no end
        return None
    printed.append(raw[at:])
    if "".join(printed).count(call["name"]) != 1:  # it wrote more than this one call
        return None
    return Form(call["name"], raw[:name], tuple(printed), tuple(blanks.items()))


def value(kind: str, text: str):
    """What the model wrote into a blank, or None if it doesn't belong there."""
    if kind == "boolean":
        return {"true": True, "false": False}.get(text.strip())
    if kind == "string":
        return text
    try:
        number = json.loads(text)
    except ValueError:
        return None
    return number if kind == "number" or isinstance(number, int) else None
