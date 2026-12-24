import re

import pytest
from answers import DONE, WAIT, click

from openpersist.actions import NOTE, parse, pattern


@pytest.mark.parametrize(
    ("text", "name", "arguments"),
    [
        (WAIT, "wait", {}),
        (click(0, 1000), "click", {"x": 0, "y": 1000}),
        ('{"action": "type", "text": "hello, world"}', "type", {"text": "hello, world"}),
        ('{"action": "key", "key": "Enter"}', "key", {"key": "Enter"}),
        ('{"action": "scroll", "direction": "down"}', "scroll", {"direction": "down"}),
    ],
)
def test_parse(text, name, arguments):
    action = parse(text)
    assert (action.name, action.arguments) == (name, arguments)


@pytest.mark.parametrize(
    "text", ["", "wait", click(1001, 5), click("05", 5), '{"action": "key", "key": "F1"}', WAIT + WAIT]
)
def test_parse_refuses(text):
    with pytest.raises(ValueError):
        parse(text)


def test_pattern_leaves_out_blocked_spots():
    allowed = pattern([(500, 100), (510, 600)])
    for spot in ((500, 100), (480, 120), (530, 610)):
        assert not re.fullmatch(allowed, click(*spot))
    for spot in ((500, 300), (530, 100), (100, 600)):
        assert re.fullmatch(allowed, click(*spot))
    assert re.fullmatch(allowed, WAIT)


def test_pattern_can_leave_out_done():
    assert re.fullmatch(pattern(), DONE)
    assert not re.fullmatch(pattern(without=["done"]), DONE)


def test_pattern_leaves_out_a_column_that_is_blocked_from_top_to_bottom():
    allowed = pattern([(500, y) for y in range(0, 1001, 50)])
    assert not re.fullmatch(allowed, '{"action": "left_click", "coordinate": [500, ]}')
    assert not re.fullmatch(allowed, click(500, 510))
    assert re.fullmatch(allowed, click(600, 510))
    assert re.fullmatch(allowed, WAIT)


def test_a_note_can_not_be_an_action():
    typed = '{"action": "type", "text": "a long enough text"}'
    for action in (WAIT, DONE, click(500, 500), typed, f"Next: {typed}", " " + WAIT, "wait"):
        assert not re.fullmatch(NOTE, action)
    for note in (
        "The cheapest flight so far is $259.",
        "Nothing new so far.",
        "「送信」ボタンはまだ押せない状態です。",
    ):
        assert re.fullmatch(NOTE, note)
