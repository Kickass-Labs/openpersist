"""Calls that a model wrote as plain text."""

import json

import httpx
import pytest
from test_engine import answered_by, delta, lines

from openpersist.server.bare import BareCall
from openpersist.server.engine import VLLM, LlamaCpp

Q = '<|"|>'


COLOUR = {"type": "object", "properties": {"colour": {"type": "string"}}}
MOVE = {"type": "object", "properties": {"x": {"type": "integer"}, "to": {"type": "string"}, "on": {}}}


def read(text: str, step: int) -> tuple[str, dict | None]:
    bare = BareCall({"press": COLOUR, "press_all": COLOUR, "move": MOVE})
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
        ("press\n<colour>blue</colour>", ("press", {"colour": "blue"})),
        (
            "move\n<x>\n12\n</x>\n<to>\n7\n</to>\n<on>true</on>\n",
            ("move", {"x": 12, "to": "7", "on": True}),
        ),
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
        "press",
        "press\n<colour>blue",
        "press\n<colour>blue</colour> is what I would do",
        "press\n<b>blue</b>",
        "press\n<colour>blue</colour><size>3</size>",
        "call",
    ],
)
def test_words_stay_words(text, step):
    assert read(text, step) == (text, None)


@pytest.mark.parametrize("step", [1, 3, 1000])
@pytest.mark.parametrize(
    ("text", "called"),
    [
        ("keep_watching", True),
        ("\nkeep_watching()\n", True),
        ("keep_watching the door", False),
        ("stop", False),  # that can be a word
        ("\n\nNo", False),
    ],
)
def test_the_name_alone_is_a_call_of_a_function_that_takes_nothing(text, called, step):
    bare = BareCall({"keep_watching": {"type": "object", "properties": {}}, "stop": {}, "press_all": COLOUR})
    said = "".join(bare.without(text[i : i + step]) for i in range(0, len(text), step)) + bare.rest()
    assert (said, bare.call) == (
        ("", {"name": "keep_watching", "arguments": "{}"}) if called else (text, None)
    )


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


async def test_the_session_gets_what_qwen_wrote_as_a_call():
    said = [delta(content=part) for part in ("press", "\n", "<colour", ">", "blue", "</colour", ">")]
    engine = answered_by(
        VLLM("http://127.0.0.1:1", "m"),
        lambda request: httpx.Response(200, text=lines(*said, delta("stop"))),
    )
    press = {"name": "press", "description": "", "parameters": COLOUR}
    parts = [part async for part in engine.stream([{"role": "user", "content": "Do it"}], [press])]
    assert parts == [[{"name": "press", "arguments": '{"colour": "blue"}'}]]
