"""Calls that a model wrote as plain text."""

import json

import httpx
import pytest
from test_engine import answered_by, delta, lines

from openpersist.server.bare import BareCall
from openpersist.server.engine import LlamaCpp

Q = '<|"|>'


def read(text: str, step: int) -> tuple[str, dict | None]:
    bare = BareCall(["press", "press_all", "move"])
    said = "".join(bare.without(text[i : i + step]) for i in range(0, len(text), step)) + bare.rest()
    return said, bare.call and (bare.call["name"], json.loads(bare.call["arguments"]))


@pytest.mark.parametrize("step", [1, 3, 1000])
@pytest.mark.parametrize(
    ("text", "call"),
    [
        (f"press{{colour:{Q}blue{Q}}}\nDone", ("press", {"colour": "blue"})),
        (f"call:press_all{{colour:{Q}a}}, b:{Q}}}", ("press_all", {"colour": "a}, b:"})),
        ("move{on:true,x:-12,y:1.5,z:null}", ("move", {"on": True, "x": -12, "y": 1.5, "z": None})),
        (
            f"move{{path:[{{x:1}},{{x:2}}],to:[{Q}a{Q},{Q}b{Q}]}}",
            ("move", {"path": [{"x": 1}, {"x": 2}], "to": ["a", "b"]}),
        ),
        ("move{}", ("move", {})),
    ],
)
def test_a_call_in_the_text_is_found(text, call, step):
    assert read(text, step) == ("", call)


@pytest.mark.parametrize("step", [1, 3, 1000])
@pytest.mark.parametrize(
    "text",
    [
        "press the button",
        "Done",
        "calling press{}",
        "press{a b}",
        f"press{{colour:{Q}blue",
        "move{x:maybe}",
        "call",
    ],
)
def test_words_stay_words(text, step):
    assert read(text, step) == (text, None)


async def test_the_session_gets_it_as_a_call():
    said = [delta(content=part) for part in ("press", "{colour:", Q, "blue", Q, "}", "\nDone")]
    engine = answered_by(
        LlamaCpp("http://127.0.0.1:1", "m"),
        lambda request: httpx.Response(200, text=lines(*said, delta("stop"))),
    )
    engine.fills_in = False
    press = {"name": "press", "description": "", "parameters": {"type": "object", "properties": {}}}
    parts = [part async for part in engine.stream([{"role": "user", "content": "Do it"}], [press])]
    assert parts == [[{"name": "press", "arguments": '{"colour": "blue"}'}]]
    assert [part async for part in engine.stream([{"role": "user", "content": "Do it"}], [])] != parts
