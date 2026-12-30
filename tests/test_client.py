import asyncio
import base64
import io
import itertools
import json
import statistics
import time
from typing import Annotated, Literal

import pytest
import websockets
from PIL import Image, ImageDraw, ImageFont
from service import serving
from test_conversation import FOREVER, WAIT, Talker, press

import openpersist
from openpersist.client import session as client
from openpersist.client.devices import differs
from openpersist.client.tools import prefers_pixels, tool
from openpersist.server import conversation, platforms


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
        serving(engine, store=store) as url,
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
        serving(engine, store=store) as url,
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
        serving(engine, store=store) as url,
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
        serving(Talker(), store=store) as url,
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
        serving(engine, store=store) as url,
        openpersist.connect("test", server=place(url), tools=[press]) as live,
    ):
        assert await live.ask("Export it") == "It is stuck."
    assert engine.prompts[1][-1]["content"] == "failed: RuntimeError: it is stuck"


async def test_a_result_that_is_too_long_is_cut_off_and_the_model_is_told(store):
    def press(button: str):
        return "é" * 30_000

    engine = Talker(_calls("Export"), ["That is a lot."])
    async with (
        serving(engine, store=store) as url,
        openpersist.connect("test", server=place(url), tools=[press]) as live,
    ):
        async with asyncio.timeout(5):
            assert await live.ask("Export it") == "That is a lot."
    told = engine.prompts[1][-1]["content"]
    assert len(told) == 20_000 and told.endswith("[cut off here: this is the beginning of 30000 characters]")


async def test_a_question_that_is_refused_says_why(store):
    async with (
        serving(Talker(["Hm?"], ["Hello."]), store=store) as url,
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
    async with serving(engine, store=store) as url:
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
    async with serving(engine, store=store, port=port):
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
        serving(engine, store=store) as url,
        openpersist.connect("test", server=place(url), tools=[press]) as live,
    ):
        assert await asyncio.wait_for(live.ask("Export it"), 5) == ""


async def test_what_is_said_while_the_server_is_gone_arrives_once_it_is_back(store):
    engine = Talker(["Hi."], ["Yes, still here."])
    async with serving(engine, store=store) as url:
        port = int(place(url).rsplit(":")[-1])
        entered = openpersist.connect("test", server=place(url))
        live = await entered.__aenter__()
        assert await live.ask("Hello") == "Hi."
    asked = asyncio.create_task(live.ask("Still there?"))
    await asyncio.sleep(0.3)
    async with serving(engine, store=store, port=port):
        assert await asyncio.wait_for(asked, 10) == "Yes, still here."
        await entered.__aexit__(None, None, None)
    assert json.dumps(engine.prompts[1]).count("Still there?") == 1


async def test_a_new_program_does_not_repeat_a_call_it_knows_nothing_about(store):
    pressed, engine = [], Talker(_calls("Buy"), ["I will check first."])

    async def stop(button: str):
        pressed.append(button)
        await asyncio.sleep(60)

    press = openpersist.Tool("press", stop, parameters=tool(stop).parameters)
    async with serving(engine, store=store) as url:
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
    async with serving(Talker(["Hello."]), store=store) as url:
        async with openpersist.connect(server=place(url)) as live:
            assert await live.ask("Hi") == "Hello."
            assert live.model == "test"
        async with openpersist.connect(server=place(url), session=live.id) as again:
            assert again.id == live.id


async def test_without_a_name_it_is_the_first_model_or_that_of_the_session(store):
    other = Talker()
    other.model = "other"
    async with serving(Talker(), other, store=store) as url:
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
    async with serving(Talker(), store=store) as url:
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
    async with serving(engine, store=store) as url:
        port = int(place(url).rsplit(":", 1)[1])
        live = openpersist.connect("test", server=place(url))
        session = await live.__aenter__()
        await session.see(b"a dog")
        await session.see(b"a cat")
    async with serving(engine, store=store, port=port):
        assert await session.ask("What do you see?") == "A cat."
        await live.__aexit__(None, None, None)
    [shown] = [part for part in engine.prompts[0][-1]["content"] if part["type"] == "image_url"]
    assert shown["image_url"]["url"].endswith("YSBjYXQ=")


async def test_an_ordinary_function_can_take_the_pictures(store):
    engine = Talker(["A screen."])
    async with (
        serving(engine, store=store) as url,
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
    with pytest.raises(openpersist.SessionError, match="wss"):
        async with openpersist.connect("test", server="ws://example.com", key="op_x"):
            pass


@pytest.mark.parametrize("transport", ["websocket", "webrtc"])
async def test_a_proxy_is_not_asked_for_what_runs_on_this_computer(store, monkeypatch, transport):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    async with serving(Talker(["Hello."]), store=store) as url:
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
        serving(engine, store=store) as url,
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


async def test_a_click_is_compared_with_the_picture_that_the_model_saw(store):
    """A warning came while the server was still waiting to ask. The model saw it, and its click was held back."""
    clicked = []

    @openpersist.aims
    def click(x: int, y: int) -> str:
        """Clicks."""
        clicked.append((x, y))

    engine = Talker(_click(211, 504), ["Done."])
    async with (
        serving(engine, store=store) as url,
        openpersist.connect("test", server=place(url), tools=[click]) as live,
    ):
        await live.see(_drawn(600))
        take = live._take

        def begins_with_an_older_one(event):
            take(event)
            if event["type"] == "response.created":
                live._decided_on = _drawn(600)

        live._take = begins_with_an_older_one
        await live.see(_drawn(200))
        assert await live.ask("Click the button") == "Done."
    assert clicked == [(211, 504)]


async def test_a_place_that_never_rests_can_still_be_clicked(store):
    clicked, left = [], itertools.cycle((600, 200))

    @openpersist.aims(size=(1280, 720))
    def click(x: int, y: int) -> str:
        """Clicks."""
        clicked.append((x, y))

    engine = Talker(*[_click(670, 363)] * 3, ["Done."])
    async with (
        serving(engine, store=store) as url,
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


def _rows(*rows) -> bytes:
    """A list in which each row has the same button at the right."""
    image = Image.new("RGB", (1280, 720), "white")
    draw = ImageDraw.Draw(image)
    for i, row in enumerate(rows):
        draw.text((60, 100 + 70 * i), row, "black", ImageFont.load_default(20))
        draw.rectangle((1000, 90 + 70 * i, 1110, 130 + 70 * i), "blue")
        draw.text((1030, 100 + 70 * i), "Add", "white", ImageFont.load_default(20))
    out = io.BytesIO()
    image.save(out, "JPEG", quality=80)
    return out.getvalue()


@pytest.mark.parametrize(
    ("now", "changed"),
    [
        (("Milo, 41", "Anna, 12", "Karl, 77"), True),  # shuffled
        (("Rosa, 90", "Anna, 12", "Milo, 41", "Karl, 77"), True),  # one came in above
        (("Anna, 12", "Karl, 77"), True),  # it is gone, and the next one moved up
        (("Anna, 13", "Milo, 58", "Karl, 70"), False),  # only the numbers changed
        (("Anna, 12", "Milo, 41", "Rosa, 90"), False),  # another row changed
    ],
)
def test_another_row_with_the_same_button_counts_as_a_change(now, changed):
    before = _rows("Anna, 12", "Milo, 41", "Karl, 77")
    assert differs(before, _rows(*now), 1055 / 1280, 180 / 720) == changed


class Pixels(Talker):
    """A model that clicks more exactly when it is asked for pixels."""

    model = "Qwen4-35B-A3B"

    def __init__(self, *answers):
        super().__init__(*answers)
        self.described = []

    def stream(self, messages, tools, *args, **settings):
        self.described.append({tool["name"]: tool for tool in tools})
        return super().stream(messages, tools, *args, **settings)

    def asked_for(self):
        places = [tools["click"]["parameters"]["properties"] for tools in self.described]
        return [(place["x"]["description"], place["y"]["description"]) for place in places]


@pytest.mark.parametrize("shows", ["watch", "see", "ask"])
async def test_a_model_that_prefers_pixels_is_asked_for_them(store, shows):
    clicked = []

    @openpersist.aims
    def click(x: int, y: float) -> None:
        """Clicks."""
        clicked.append((x, y))

    engine = Pixels(_click(640, 360), ["Done."])
    async with (
        serving(engine, store=store) as url,
        openpersist.connect(engine.model, server=place(url), tools=[click]) as live,
    ):
        if shows == "watch":
            live.watch(lambda: _drawn(600), every=60)
        elif shows == "see":
            await live.see(_drawn(600))
        pictures = [_drawn(600)] if shows == "ask" else []
        assert await live.ask("Click the button", *pictures) == "Done."
    assert clicked == [(500, 500)]
    assert set(engine.asked_for()) == {
        (
            "0 at the left edge of the screen, 1280 at the right edge",
            "0 at the top edge of the screen, 720 at the bottom edge",
        )
    }


async def test_pixels_follow_the_size_of_the_picture(store):
    clicked = []

    @openpersist.aims
    def click(x: int, y: int) -> None:
        """Clicks."""
        clicked.append((x, y))

    small = Image.new("RGB", (640, 400))
    small.save(out := io.BytesIO(), "PNG")
    engine = Pixels(_click(640, 360), ["Done."], _click(320, 200), ["Done."])
    async with (
        serving(engine, store=store) as url,
        openpersist.connect(engine.model, server=place(url), tools=[click]) as live,
    ):
        for picture in (_drawn(600), out.getvalue()):
            await live.see(picture)
            assert await live.ask("Click the middle") == "Done."
    assert clicked == [(500, 500), (500, 500)]
    assert "640 at the right" in engine.asked_for()[-1][0]


@pytest.mark.parametrize("asks", ["size", "words"])
async def test_your_own_way_of_asking_wins_over_pixels(store, asks):
    clicked = []

    @openpersist.aims(size=(1000, 1000))
    def click(x: int, y: int) -> None:
        """Clicks."""
        clicked.append((x, y))

    def described(x: Annotated[int, "0 to 1000"], y: int) -> None:
        """Clicks."""
        clicked.append((x, y))

    described.__name__ = "click"
    aimed = click if asks == "size" else openpersist.aims(described)
    engine = Pixels(_click(640, 360), ["Done."])
    async with (
        serving(engine, store=store) as url,
        openpersist.connect(engine.model, server=place(url), tools=[aimed]) as live,
    ):
        await live.see(_drawn(600))
        assert await live.ask("Click the button") == "Done."
    assert clicked == [(640, 360)]
    assert "1000 at the bottom" in engine.asked_for()[0][1]


@pytest.mark.parametrize(
    ("model", "pixels"),
    [
        ("accounts/fireworks/models/inkling-2-small", True),
        ("Qwen/Qwen4-35B-A3B", True),
        ("deepseek-v4.1-flash", True),
        ("gemma-4-12b", False),
        ("qwen3.5-4b", False),
        ("Holo4-35B", False),
    ],
)
def test_which_models_prefer_pixels(model, pixels):
    assert prefers_pixels(model) == pixels


def test_a_place_in_pixels_that_is_none_is_left_for_the_function_to_refuse():
    def click(x: int, y: int) -> None: ...

    known = openpersist.aims(click)
    for wrong in ('{"x": "left", "y": 3}', '{"x": 1e999, "y": 3}', '{"x": 3}', "[]", "{"):
        assert known.from_pixels(wrong, 1280, 720) == wrong


def test_a_function_that_aims_needs_a_place():
    def press(button: str) -> None: ...

    with pytest.raises(TypeError, match="needs x and y"):
        openpersist.aims(press)


JPEG = b"\xff\xd8\xff a screen"


@pytest.mark.parametrize("knows", [True, False])
async def test_a_picture_goes_as_it_is_to_a_server_that_takes_it(store, monkeypatch, knows):
    if not knows:  # as a server before 0.15
        describe = conversation.Conversation._describe
        monkeypatch.setattr(
            conversation.Conversation,
            "_describe",
            lambda self: {k: v for k, v in describe(self).items() if k != "takes_bare_pictures"},
        )
    came, loads = [], conversation._bare_picture
    monkeypatch.setattr(conversation, "_bare_picture", lambda m: came.append(type(m)) or loads(m))
    engine = Talker(["A screen."])
    async with (
        serving(engine, store=store) as url,
        openpersist.connect("test", server=place(url)) as live,
    ):
        await live.see(JPEG)
        assert await live.ask("What is it?") == "A screen."
    assert (bytes in came) == knows
    [shown] = [part for part in engine.prompts[0][-1]["content"] if part["type"] == "image_url"]
    assert shown["image_url"]["url"] == "data:image/jpeg;base64," + base64.b64encode(JPEG).decode()


@pytest.mark.parametrize(("headers", "packed"), [({}, False), ({"X-Forwarded-For": "10.0.0.7"}, True)])
async def test_nothing_is_packed_on_one_computer(store, headers, packed):
    async with (
        serving(Talker(), store=store) as url,
        websockets.asyncio.client.connect(url, additional_headers=headers) as socket,
    ):
        assert bool(socket.protocol.extensions) == packed


async def test_temperature_and_reasoning_are_the_apps_to_choose(store):
    class Asked(Talker):
        async def stream(self, *args, **options):
            asked.append((options.get("temperature"), options.get("effort")))
            async for part in super().stream(*args, **options):
                yield part

    asked = []
    async with serving(Asked(["Hi."]), store=store) as url:
        server = url.split("/v1/")[0]
        async with openpersist.connect("test", server=server, temperature=0.7, reasoning="low") as live:
            assert await live.ask("Hello") == "Hi."
    assert asked == [(0.7, "low")]


async def test_a_program_goes_on_where_it_stopped_with_a_file(store, tmp_path, caplog):
    engine, file = Talker(["Hello Ann."], ["You are Ann."], ["Who?"]), tmp_path / "front.session"
    async with serving(engine, store=store) as url:

        async def ask(text):
            async with openpersist.connect("test", server=place(url), session=file) as live:
                return live.id, await live.ask(text)

        first, _ = await ask("I'm Ann")
        second, _ = await ask("Who am I?")
        assert first == second == file.read_text() and "I'm Ann" in json.dumps(engine.prompts[1])
        file.write_text("gone")  # the server was set up anew
        third, answer = await ask("Who am I?")
        assert answer == "Who?" and third == file.read_text() not in (first, "gone")
    assert "a new one" in caplog.text


async def test_a_short_key_opens_a_session(store, monkeypatch):
    from openpersist.server.door import OneKey

    async with serving(Talker(["Hello."]), store=store, door=OneKey("a long secret key")) as url:
        monkeypatch.setenv("OPENPERSIST_SERVER", place(url))
        with pytest.raises(openpersist.SessionError, match="OPENPERSIST_KEY"):
            openpersist.short_key()
        with pytest.raises(openpersist.SessionError, match="key"):
            await asyncio.to_thread(openpersist.short_key, key="wrong")
        monkeypatch.setenv("OPENPERSIST_KEY", "a long secret key")
        short = await asyncio.to_thread(openpersist.short_key, 30)
        assert short.startswith("ek_")
        async with openpersist.connect(key=short) as live:
            assert await live.ask("Hi") == "Hello."
