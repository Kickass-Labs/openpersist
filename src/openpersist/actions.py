"""The actions a model may answer with, and how its text becomes one."""

import json
import re
from collections import defaultdict
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass

KEYS = ("Enter", "Tab", "Escape", "Backspace")

NEARBY = 25  # presses this close together, on the 0-1000 scale, count as the same spot


def pattern(blocked: Sequence[tuple[int, int]] = (), without: Collection[str] = ()) -> str:
    """The form an answer must have, leaving out presses near a blocked spot and the actions named in `without`.

    The model server is held to this, so an answer is always one well-formed action that is allowed.
    """
    clicks = [_click(_NUMBER, _NUMBER)]
    if blocked:
        # The blocked spots that each X is near decide which Y may follow it.
        columns = defaultdict(list)
        for x in range(1001):
            columns[tuple(by for bx, by in blocked if abs(x - bx) <= NEARBY)].append(x)
        clicks = []
        for near, xs in columns.items():
            ys = [y for y in range(1001) if all(abs(y - by) > NEARBY for by in near)]
            if ys:  # a column may be blocked from top to bottom
                clicks.append(_click(_one_of(xs), _one_of(ys)))
    others = {
        "wait": r'\{"action": "wait"\}',
        "type": r'\{"action": "type", "text": "[^"\\\n]{1,200}"\}',
        "key": rf'\{{"action": "key", "key": "{_one_of(KEYS)}"\}}',
        "scroll": r'\{"action": "scroll", "direction": "(?:up|down)"\}',
        "done": r'\{"action": "done"\}',
    }
    return "|".join([*clicks, *(p for name, p in others.items() if name not in without)])


def _click(x: str, y: str) -> str:
    return rf'\{{"action": "left_click", "coordinate": \[{x}, {y}\]\}}'


def _one_of(values: Iterable) -> str:
    return f"(?:{'|'.join(map(str, values))})"


_NUMBER = r"(?:[0-9]|[1-9][0-9]|[1-9][0-9][0-9]|1000)"
PATTERN = pattern()

# The form of a note, which is not an action. After a row of actions some models answer with one more, even when
# asked for a note, so a note is one line without the brackets that every action has.
NOTE = r"[^ \n{}][^\n{}]{14,399}"

# JSON with these names is what Qwen models were trained to answer with. The same model given a plain
# "click X Y" to write missed far more often.
INSTRUCTIONS = """You control one browser window. You see its screen, live. Reply with exactly one action as JSON:
{"action": "left_click", "coordinate": [x, y]} - press at that point; x and y are 0-1000, relative to the width and height of the screen
{"action": "type", "text": "..."} - type into the field that has focus
{"action": "key", "key": "..."} - press one of Enter, Tab, Escape, Backspace
{"action": "scroll", "direction": "up"} or {"action": "scroll", "direction": "down"}
{"action": "wait"} - nothing should be done right now. You keep watching the screen
{"action": "done"} - you have carried out every step of the task. Never answer this while you are waiting for something to appear or change"""


@dataclass(frozen=True)
class Action:
    name: str
    arguments: dict

    @property
    def arguments_json(self) -> str:
        return json.dumps(self.arguments)

    def is_like(self, other: "Action") -> bool:
        """The same action, or a press on about the same spot, or a scroll in either direction."""
        if self.name != other.name:
            return False
        if self.name == "click":
            return all(abs(self.arguments[k] - other.arguments[k]) <= NEARBY for k in "xy")
        return self.name == "scroll" or self.arguments == other.arguments


def parse(text: str) -> Action:
    """Raises ValueError if the text is not exactly one action."""
    text = text.strip()
    if not re.fullmatch(PATTERN, text):
        raise ValueError(f"not an action: {text[:80]!r}")
    arguments = json.loads(text, strict=False)
    name = arguments.pop("action")
    if name == "left_click":
        x, y = arguments["coordinate"]
        return Action("click", {"x": x, "y": y})
    return Action(name, arguments)
