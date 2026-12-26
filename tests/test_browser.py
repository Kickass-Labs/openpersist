"""The whole path with a real browser and a scripted model."""

import asyncio
import functools
from pathlib import Path

from answers import DONE, click
from service import ScriptedEngine, serving

from openpersist.client import cli, live
from openpersist.client.browser import Browser

DEMO = (Path(__file__).parent.parent / "examples" / "demo.html").as_uri()


async def run(url, browser, approve):
    seen = []
    await live.run(browser, "goal", url.split("/v1")[0], "test", approve, seen.append)
    return seen[1:]  # the first line only names the session


async def middle_of(browser, selector):
    """In the model's 0-1000 scale."""
    box = await browser.page.locator(selector).bounding_box()
    size = browser.page.viewport_size
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    return round(x * 1000 / size["width"]), round(y * 1000 / size["height"])


async def test_the_command_takes_the_server_and_model_there_are(store, monkeypatch, capsys):
    async with serving(ScriptedEngine(DONE), store=store) as url:
        monkeypatch.setenv("OPENPERSIST_SERVER", url.split("/v1")[0] + "/")
        monkeypatch.setattr(cli, "Browser", functools.partial(Browser, headless=True))
        monkeypatch.setattr("sys.argv", ["openpersist", DEMO, "goal"])
        async with asyncio.timeout(30):
            await asyncio.to_thread(cli.main)
    assert "Done. Session" in capsys.readouterr().out


async def never(*_):
    raise AssertionError("asked for approval of a harmless press")


async def test_presses_the_right_button_and_finishes(store):
    async with Browser(DEMO, headless=True) as browser:
        x, y = await middle_of(browser, "#export")
        async with serving(ScriptedEngine(click(x, y), DONE), store=store) as url:
            seen = await run(url, browser, never)
        assert seen[0].endswith(": ok")
        assert "Exporting" in await browser.page.inner_text("#status")


async def test_a_refused_press_does_not_happen(store):
    asked = []

    async def refuse(name, arguments, label):
        asked.append(label)
        return False

    async with Browser(DEMO, headless=True) as browser:
        await browser.page.evaluate("document.getElementById('discard').textContent = 'Delete report'")
        x, y = await middle_of(browser, "#discard")
        async with serving(ScriptedEngine(click(x, y), DONE), store=store) as url:
            seen = await run(url, browser, refuse)
        assert asked == ["Delete report"]
        assert "refused by the user" in seen[0]
        assert "not been exported" in await browser.page.inner_text("#status")


async def test_a_yes_does_not_carry_over_to_a_changed_screen(store):
    async with Browser(DEMO, headless=True) as browser:
        await browser.page.evaluate("document.getElementById('discard').textContent = 'Submit'")

        async def approve_late(name, arguments, label):
            await browser.page.evaluate("document.getElementById('discard').textContent = 'Delete all'")
            return True

        x, y = await middle_of(browser, "#discard")
        async with serving(ScriptedEngine(click(x, y), DONE), store=store) as url:
            seen = await run(url, browser, approve_late)
        assert "screen changed" in seen[0]
        assert "not been exported" in await browser.page.inner_text("#status")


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
