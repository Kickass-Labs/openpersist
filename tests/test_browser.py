"""The browser agent of the examples, with a real browser and a scripted model."""

import argparse
import json
from pathlib import Path

import browser as example
import pytest
from service import serving
from test_conversation import Talker
from window import Browser, functions

DEMO = (Path(__file__).parent.parent / "examples" / "demo.html").as_uri()


async def middle_of(browser, selector):
    """In the model's 0-1000 scale."""
    box = await browser.page.locator(selector).bounding_box()
    size = browser.page.viewport_size
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    return round(x * 1000 / size["width"]), round(y * 1000 / size["height"])


async def test_the_example_works_until_the_model_says_that_it_is_done(store, capsys):
    async with Browser(DEMO, headless=True) as window:
        x, y = await middle_of(window, "#export")
    engine = Talker([[{"name": "click", "arguments": json.dumps({"x": x, "y": y})}]], ["It is exporting."])
    asked = {"url": DEMO, "goal": "Export it.", "model": "", "session": "", "record": None, "headless": True}
    async with serving(engine, store=store) as url:
        await example.run(argparse.Namespace(server=url.split("/v1")[0], **asked))
    said = capsys.readouterr().out
    assert f"click {{'x': {x}, 'y': {y}}}: ok" in said and said.endswith("It is exporting.\n")
    assert engine.tools[0] == ["click", "type", "key", "scroll", "keep_watching"]


@pytest.mark.parametrize(
    ("words", "then", "came_of_it"),
    [("Delete report", None, "refused: the user"), ("Submit", "Delete all", "not done: the screen changed")],
)
async def test_a_risky_press_waits_for_a_yes_to_just_that(words, then, came_of_it):
    asked = []
    async with Browser(DEMO, headless=True) as window:
        change = "document.getElementById('discard').textContent = "

        async def approve(label):
            asked.append(label)
            if then:
                await window.page.evaluate(change + json.dumps(then))
            return bool(then)

        await window.page.evaluate(change + json.dumps(words))
        x, y = await middle_of(window, "#discard")
        click = functions(window, approve)[0]
        assert (await click(x=x, y=y)).startswith(came_of_it)
        assert asked == [words]
        assert "not been exported" in await window.page.inner_text("#status")


async def test_risk_of_enter_follows_the_form():
    async with Browser("data:text/html,<form><input id=q><button>Search</button></form>", headless=True) as b:
        await b.page.focus("#q")
        assert await b.risk("key", {"key": "Enter"}) is None
        await b.page.evaluate("document.querySelector('button').textContent = 'Pay now'")
        assert await b.risk("key", {"key": "Enter"}) == "Pay now"


async def test_records_a_video(tmp_path):
    async with Browser(DEMO, headless=True, record_to=str(tmp_path)):
        pass
    [video] = tmp_path.glob("*.webm")
    assert video.stat().st_size > 0
