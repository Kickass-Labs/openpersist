import asyncio
import io
import itertools
import json
import statistics
import time
from typing import Annotated, Literal

import pytest
from PIL import Image, ImageDraw, ImageFont
from service import serving
from test_conversation import FOREVER, WAIT, Talker, press

import openpersist
from openpersist.client import live as browser
from openpersist.client import session as client
from openpersist.client.devices import differs
from openpersist.client.tools import tool
from openpersist.server import platforms


def place(url):
    return url.split("/v1/")[0]


async def picture():
    return b"a screen"


async def test_functions_are_called_and_their_results_answered(store):
    pressed = []

    async def press(button: str) -> str:
        """Press a button"""
        pressed.append(button)
        return f"{button} is pressed"

    engine = Talker(_calls("Export"), [WAIT], ["It is exported."])
    async with (
        serving(engine, store=store, app="") as url,
        openpersist.connect("test", server=place(url), instructions="Help.", tools=[press]) as live,
    ):
        screens = iter(range(100))

        async def changing():
            return b"screen %d" % next(screens)

        live.watch(changing, every=0.02)
        assert await live.ask("Export it") == "It is exported."
    assert pressed == ["Export"]
    assert engine.tools[0] == ["press", "keep_watching"]
    assert engine.prompts[1][-2]["content"] == "Export is pressed"
    assert engine.prompts[1][-1]["content"][0]["type"] == "image_url"  # a fresh look after the press


async def test_the_first_answer_has_seen_a_picture_even_from_a_slow_camera(store):
    async def camera():
        await asyncio.sleep(0.3)
        return b"a door"

    engine = Talker(["A door."])
    async with (
        serving(engine, store=store, app="") as url,
        openpersist.connect("test", server=place(url)) as live,
    ):
        live.watch(camera)
        async with asyncio.timeout(5):
            assert await live.ask("What do you see?") == "A door."
    assert "image_url" in json.dumps(engine.prompts[0])


@pytest.mark.parametrize("shown", ["watched", "seen once"])
async def test_a_function_that_changes_nothing_on_the_screen_costs_no_time(store, monkeypatch, shown):
    monkeypatch.setattr("openpersist.server.conversation.WAIT_FOR_PICTURE", 60)

    def press(button: str) -> str:
        """Press a button"""
        return "ok"

    engine = Talker(_calls("Export"), ["It is exported."])
    async with (
        serving(engine, store=store, app="") as url,
        openpersist.connect("test", server=place(url), tools=[press]) as live,
    ):
        if shown == "watched":
            live.watch(picture, every=0.02)
            await asyncio.sleep(0.1)
        else:
            await live.see(b"a screen")
        async with asyncio.timeout(5):
            assert await live.ask("Export it") == "It is exported."


async def test_what_a_picture_takes_counts_towards_the_pause_after_it(store):
    taken = []

    async def picture():
        taken.append(time.monotonic())
        await asyncio.sleep(0.1)
        return b"screen %d" % len(taken)

    async with (
        serving(Talker(), store=store, app="") as url,
        openpersist.connect("test", server=place(url)) as live,
    ):
        live.watch(picture, every=0.15)
        await asyncio.sleep(1.5)
    assert statistics.median(b - a for a, b in itertools.pairwise(taken)) < 0.2


def _calls(*buttons):
    return [[call for button in buttons for call in press(button)]]


async def test_a_function_that_fails_is_reported_to_the_model(store):
    def press(button: str):
        raise RuntimeError("it is stuck")

    engine = Talker(_calls("Export"), ["It is stuck."])
    async with (
        serving(engine, store=store, app="") as url,
        openpersist.connect("test", server=place(url), tools=[press]) as live,
    ):
        assert await live.ask("Export it") == "It is stuck."
    assert engine.prompts[1][-1]["content"] == "failed: RuntimeError: it is stuck"


async def test_a_result_that_is_too_long_is_cut_off_and_the_model_is_told(store):
    def press(button: str):
        return "é" * 30_000

    engine = Talker(_calls("Export"), ["That is a lot."])
    async with (
        serving(engine, store=store, app="") as url,
        openpersist.connect("test", server=place(url), tools=[press]) as live,
    ):
        async with asyncio.timeout(5):
            assert await live.ask("Export it") == "That is a lot."
    told = engine.prompts[1][-1]["content"]
    assert len(told) == 20_000 and told.endswith("[cut off here: this is the beginning of 30000 characters]")


async def test_a_question_that_is_refused_says_why(store):
    async with (
        serving(Talker(["Hm?"], ["Hello."]), store=store, app="") as url,
        openpersist.connect("test", server=place(url)) as live,
    ):
        async with asyncio.timeout(5):
            with pytest.raises(openpersist.SessionError, match="1 to 20000 characters"):
                await live.ask("a" * 20_001)
            async for event in live:
                if event["type"] == "response.done":
                    break
            assert await live.ask("Hi") == "Hello."


@pytest.mark.parametrize("when", ["while the function runs", "while the model writes"])
async def test_it_goes_on_after_the_server_was_gone(store, when):
    pressed, running, go = [], asyncio.Event(), asyncio.Event()

    async def press(button: str):
        pressed.append(button)
        running.set()
        await go.wait()

    engine = Talker(_calls("Export"), ["Done."])
    if when == "while the model writes":
        engine = Talker([FOREVER], ["Done."])
    async with serving(engine, store=store, app="") as url:
        port = int(place(url).rsplit(":")[-1])
        entered = openpersist.connect("test", server=place(url), tools=[press])
        live = await entered.__aenter__()
        live.watch(picture)
        asked = asyncio.create_task(live.ask("Export it"))
        if when == "while the function runs":
            await running.wait()
        else:
            while not engine.prompts:
                await asyncio.sleep(0.01)
    if when == "while the function runs":
        go.set()  # it finishes while there is no server
        await asyncio.sleep(0.05)
    async with serving(engine, store=store, port=port, app=""):
        assert await asyncio.wait_for(asked, 10) == "Done."
        await entered.__aexit__(None, None, None)
    assert pressed == (["Export"] if when == "while the function runs" else [])
    last = json.dumps(engine.prompts[-1])
    assert last.count("Export it") == 1 and len(engine.prompts) == 2


async def test_a_model_that_says_nothing_after_a_call_does_not_keep_the_program_waiting(store):
    """Gemma 4 E2B did this in the smallest example. There is no screen that it could be watching."""

    def press(button: str):
        return "ok"

    engine = Talker(_calls("Export"), [])
    async with (
        serving(engine, store=store, app="") as url,
        openpersist.connect("test", server=place(url), tools=[press]) as live,
    ):
        assert await asyncio.wait_for(live.ask("Export it"), 5) == ""


async def test_the_session_goes_on_while_a_function_runs_in_the_background(store):
    exported, shown, go = [], [], asyncio.Event()

    @openpersist.background
    async def export(button: str):
        exported.append(button)
        await go.wait()
        return "Saved as a.pdf"

    def press(button: str):
        return "pressed"

    async def look():
        shown.append(1)
        return b"screen %d" % len(shown)

    slow = [[{"name": "export", "arguments": '{"button": "A"}'}]]
    engine = Talker(slow, ["Started."], _calls("B"), ["Pressed."], ["It is saved."])
    async with (
        serving(engine, store=store, app="") as url,
        openpersist.connect("test", server=place(url), tools=[export, press]) as live,
    ):
        live.watch(look, every=0.05)
        assert await asyncio.wait_for(live.ask("Export A"), 5) == "Started."
        assert await asyncio.wait_for(live.ask("Press B"), 5) == "Pressed."
        before = len(shown)
        await asyncio.sleep(0.3)
        assert len(shown) > before and exported == ["A"]
        go.set()
        await _says(live, "It is saved.")
    assert "Saved as a.pdf" in json.dumps(engine.prompts[4])


async def _says(live, text):
    async with asyncio.timeout(10):
        async for event in live:
            if event["type"] == "response.output_text.done" and event["text"] == text:
                return


async def test_a_function_in_the_background_goes_on_while_the_server_is_gone(store):
    exported, go = [], asyncio.Event()

    @openpersist.background
    async def press(button: str):
        exported.append(button)
        await go.wait()

    engine = Talker(_calls("A"), ["Started."], ["It is saved."])
    async with serving(engine, store=store, app="") as url:
        port = int(place(url).rsplit(":")[-1])
        entered = openpersist.connect("test", server=place(url), tools=[press])
        live = await entered.__aenter__()
        assert await live.ask("Export A") == "Started."
    go.set()
    await asyncio.sleep(0.05)
    async with serving(engine, store=store, port=port, app=""):
        await _says(live, "It is saved.")
        await asyncio.sleep(1.5)
        await entered.__aexit__(None, None, None)
    assert exported == ["A"] and len(engine.prompts) == 3


async def test_a_new_program_does_not_repeat_what_ran_in_the_background(store):
    exported, engine = [], Talker(_calls("A"), ["Started."], ["I don't know whether it is saved."])

    @openpersist.background
    async def press(button: str):
        exported.append(button)
        await asyncio.sleep(60)

    async with serving(engine, store=store, app="") as url:
        async with openpersist.connect("test", server=place(url), tools=[press]) as live:
            assert await live.ask("Export A") == "Started."
            id = live.id
        async with openpersist.connect("test", server=place(url), tools=[press], session=id) as live:
            await _says(live, "I don't know whether it is saved.")
    assert exported == ["A"] and client.UNKNOWN in json.dumps(engine.prompts[2])


async def test_what_is_said_while_the_server_is_gone_arrives_once_it_is_back(store):
    engine = Talker(["Hi."], ["Yes, still here."])
    async with serving(engine, store=store, app="") as url:
        port = int(place(url).rsplit(":")[-1])
        entered = openpersist.connect("test", server=place(url))
        live = await entered.__aenter__()
        assert await live.ask("Hello") == "Hi."
    asked = asyncio.create_task(live.ask("Still there?"))
    await asyncio.sleep(0.3)
    async with serving(engine, store=store, port=port, app=""):
        assert await asyncio.wait_for(asked, 10) == "Yes, still here."
        await entered.__aexit__(None, None, None)
    assert json.dumps(engine.prompts[1]).count("Still there?") == 1


async def test_a_new_program_does_not_repeat_a_call_it_knows_nothing_about(store):
    pressed, engine = [], Talker(_calls("Buy"), ["I will check first."])

    async def stop(button: str):
        pressed.append(button)
        await asyncio.sleep(60)

    press = openpersist.Tool("press", stop, parameters=tool(stop).parameters)
    async with serving(engine, store=store, app="") as url:
        async with openpersist.connect("test", server=place(url), tools=[press]) as live:
            await live.say("Buy it")
            while not pressed:
                await asyncio.sleep(0.01)
            id = live.id
        async with openpersist.connect("test", server=place(url), tools=[press], session=id) as live:
            async for event in live:
                if event["type"] == "response.output_text.done":
                    break
    assert pressed == ["Buy"]
    assert engine.prompts[1][-1]["content"] == client.UNKNOWN


async def test_a_server_with_one_model_needs_no_name(store):
    async with serving(Talker(["Hello."]), store=store, app="") as url:
        async with openpersist.connect(server=place(url)) as live:
            assert await live.ask("Hi") == "Hello."
            assert live.model == "test"
        async with openpersist.connect(server=place(url), session=live.id) as again:
            assert again.id == live.id


async def test_without_a_name_it_is_the_first_model_or_that_of_the_session(store):
    other = Talker()
    other.model = "other"
    async with serving(Talker(), other, store=store, app="") as url:
        async with openpersist.connect(server=place(url)) as live:
            assert live.model == "test"
        async with openpersist.connect("other", server=place(url)) as live:
            pass
        async with openpersist.connect(server=place(url), session=live.id) as again:
            assert again.model == "other"


async def test_an_address_without_a_server_is_named():
    with pytest.raises(openpersist.SessionError, match="there is no server at ws://127.0.0.1:9. Start one"):
        async with openpersist.connect(server="ws://127.0.0.1:9"):
            pass


async def test_a_refusal_says_why(store):
    async with serving(Talker(), store=store, app="") as url:
        with pytest.raises(openpersist.SessionError, match="unknown model; this server has test"):
            async with openpersist.connect("other", server=place(url)):
                pass
        bad = openpersist.Tool("keep_watching", print)
        with pytest.raises(openpersist.SessionError, match="built in"):
            async with openpersist.connect("test", server=place(url), tools=[bad]):
                pass


def test_a_function_becomes_a_tool():
    def click(
        x: Annotated[int, "0 is the left edge", {"minimum": 0}],
        button: Literal["left", "right"] = "left",
        names: list[str] | None = None,
    ):
        """Click somewhere."""

    assert tool(click).describe() == {
        "type": "function",
        "name": "click",
        "description": "Click somewhere.",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "0 is the left edge", "minimum": 0},
                "button": {"enum": ["left", "right"]},
                "names": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]},
            },
            "required": ["x"],
            "additionalProperties": False,
        },
    }
    with pytest.raises(TypeError, match="needs a type hint"):
        tool(lambda x: x)


async def test_the_newest_picture_is_shown_again_after_a_break(store):
    engine = Talker(["A cat."])
    async with serving(engine, store=store, app="") as url:
        port = int(place(url).rsplit(":", 1)[1])
        live = openpersist.connect("test", server=place(url))
        session = await live.__aenter__()
        await session.see(b"a dog")
        await session.see(b"a cat")
    async with serving(engine, store=store, port=port, app=""):
        assert await session.ask("What do you see?") == "A cat."
        await live.__aexit__(None, None, None)
    [shown] = [part for part in engine.prompts[0][-1]["content"] if part["type"] == "image_url"]
    assert shown["image_url"]["url"].endswith("YSBjYXQ=")


async def test_an_ordinary_function_can_take_the_pictures(store):
    engine = Talker(["A screen."])
    async with (
        serving(engine, store=store, app="") as url,
        openpersist.connect("test", server=place(url)) as live,
    ):
        live.watch(lambda: b"a screen", every=0.02)
        await asyncio.sleep(0.2)
        assert await live.ask("What do you see?") == "A screen."
    assert engine.prompts[0][-1]["content"][0]["type"] == "image_url"


async def test_a_missing_address_is_explained(monkeypatch, unused_tcp_port):
    monkeypatch.delenv("OPENPERSIST_SERVER", raising=False)
    monkeypatch.setattr(client, "HERE", f"ws://127.0.0.1:{unused_tcp_port}")
    with pytest.raises(openpersist.SessionError, match="set OPENPERSIST_SERVER"):
        async with openpersist.connect("test"):
            pass


async def test_a_key_is_never_sent_unencrypted():
    with pytest.raises(browser.SessionError, match="wss"):
        await browser.run(None, "a goal", "ws://example.com", "test", None, key="op_x")


@pytest.mark.parametrize("transport", ["websocket", "webrtc"])
async def test_a_proxy_is_not_asked_for_what_runs_on_this_computer(store, monkeypatch, transport):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    async with serving(Talker(["Hello."]), store=store, app="") as url:
        async with openpersist.connect("test", server=place(url), transport=transport) as live:
            assert await live.ask("Hi") == "Hello."
            assert live.transport == transport
        await platforms.at(place(url).replace("ws", "http", 1))  # raises if nothing can be reached


def _drawn(left: int, label: str = "") -> bytes:
    """A screen with one button, whose left edge is there."""
    image = Image.new("RGB", (1280, 720), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((left, 340, left + 140, 386), "blue")
    draw.text((left + 40, 350), label, "white", ImageFont.load_default(24))
    out = io.BytesIO()
    image.save(out, "JPEG", quality=80)
    return out.getvalue()


def _click(x: int, y: int) -> list:
    return [[{"name": "click", "arguments": json.dumps({"x": x, "y": y})}]]


@pytest.mark.parametrize("shows", ["watch", "see"])
async def test_a_click_waits_for_another_look_if_the_button_moved(store, shows):
    clicked, screens = [], [_drawn(600), _drawn(200)]

    @openpersist.aims
    def click(x: int, y: int) -> str:
        """Clicks."""
        clicked.append((x, y))

    engine = Talker(_click(523, 504), _click(211, 504), ["Done."])
    async with (
        serving(engine, store=store, app="") as url,
        openpersist.connect("test", server=place(url), tools=[click]) as live,
    ):
        now = screens[0]
        if shows == "watch":
            live.watch(lambda: now, every=60)
        else:
            await live.see(now)
        check = live._has_changed

        async def moves_first(*args):
            nonlocal now
            if now is screens[0]:
                now = screens[1]
                if shows == "see":
                    await live.see(now)
            return await check(*args)

        live._has_changed = moves_first
        assert await live.ask("Click the button") == "Done."
    assert clicked == [(211, 504)]
    assert "the screen changed at that place" in engine.prompts[1][-2]["content"]
    described = click.parameters["properties"]["x"]
    assert described["description"] == "0 at the left edge of the screen, 1000 at the right edge"


async def test_a_place_that_never_rests_can_still_be_clicked(store):
    clicked, left = [], itertools.cycle((600, 200))

    @openpersist.aims(size=(1280, 720))
    def click(x: int, y: int) -> str:
        """Clicks."""
        clicked.append((x, y))

    engine = Talker(*[_click(670, 363)] * 3, ["Done."])
    async with (
        serving(engine, store=store, app="") as url,
        openpersist.connect("test", server=place(url), tools=[click]) as live,
    ):
        live.watch(lambda: _drawn(next(left)), every=60)
        assert await live.ask("Click the button") == "Done."
    assert len(clicked) >= 1


def test_only_what_changes_at_the_place_counts():
    button = _drawn(600, "Save")
    assert not differs(button, _drawn(600, "Save"), 0.52, 0.5)
    assert differs(button, _drawn(600, "Delete"), 0.52, 0.5)
    assert differs(button, _drawn(200, "Save"), 0.52, 0.5)
    assert not differs(button, _drawn(200, "Save"), 0.9, 0.9)
    assert not differs(
        button, _drawn(600, "Save"), 1.4, 0.5
    )  # off the screen: that is for the function to say


def test_a_function_that_aims_needs_a_place():
    def press(button: str) -> None: ...

    with pytest.raises(TypeError, match="needs x and y"):
        openpersist.aims(press)
