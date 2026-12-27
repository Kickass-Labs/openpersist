"""What the model said of a picture holds when the same picture comes back."""

import base64
import io
import json

import numpy as np
from PIL import Image, ImageDraw
from service import send, serving
from test_conversation import FOREVER, begin, type_text, until
from test_once import reports, watched
from websockets.asyncio.client import connect

from openpersist.server.reflex import Known, Likely, Reflexes, read

YES, NO = {"ready": True}, {"ready": False}


def screen(status: int = 0, clock: int = 0) -> bytes:
    """Squares of grey in the middle and in a corner."""
    image = Image.new("RGB", (640, 360), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((300, 160, 340, 200), fill=(status,) * 3)
    draw.rectangle((600, 8, 623, 23), fill=(clock,) * 3)
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def learned(*looks):
    reflexes = Reflexes()
    reflexes.about("a job")
    for picture, so in looks:
        reflexes.learn(read(picture), so)
    return reflexes


def test_only_the_same_picture_is_known():
    reflexes = learned((screen(0), NO), (screen(200), YES))
    assert reflexes.recall(read(screen(200))) == Known(YES)
    assert reflexes.recall(read(screen(0))) == Known(NO)
    assert reflexes.recall(read(screen(100))) is None


def test_the_newest_answer_to_a_picture_counts():
    reflexes = learned((screen(0), YES), (screen(0), NO))
    assert reflexes.recall(read(screen(0))) == Known(NO)


def test_with_another_job_nothing_is_known():
    reflexes = learned((screen(0), YES))
    reflexes.about("another job")
    assert reflexes.recall(read(screen(0))) is None


def test_two_things_that_were_so_one_by_one_are_not_known_to_be_so_together():
    reflexes = learned((screen(0, 0), NO), (screen(200, 0), NO), (screen(0, 200), NO))
    assert reflexes.recall(read(screen(200, 200))) is None


def test_a_spot_that_keeps_changing_makes_an_answer_likely_and_not_known():
    reflexes = learned(*[(screen(0, clock), NO) for clock in (0, 50, 100, 150)], (screen(200, 200), YES))
    known = reflexes.recall(read(screen(200, 250)))
    assert type(known) is Likely
    assert known.so == YES
    reflexes.forget(known.look)
    assert reflexes.recall(read(screen(200, 250))) is None


def test_what_differs_only_in_such_a_spot_is_left_to_the_model():
    reflexes = learned(*[(screen(status), NO) for status in (0, 50, 100, 150)], (screen(200), YES))
    assert reflexes.recall(read(screen(250))) is None


def test_nothing_is_likely_when_much_of_the_picture_keeps_changing():
    noise = np.random.default_rng(1)
    reflexes = Reflexes()
    reflexes.about("a job")
    for so in (NO, NO, NO, NO, NO, YES):
        reflexes.learn(noise.integers(0, 255, (180, 320, 3), np.uint8), so)
    assert reflexes.recall(noise.integers(0, 255, (180, 320, 3), np.uint8)) is None


async def see(socket, picture: bytes) -> None:
    await send(
        socket,
        "input_image_buffer.append",
        image=f"data:image/png;base64,{base64.b64encode(picture).decode()}",
    )


async def called(socket) -> list[str]:
    done = (await until(socket, "response.done"))[-1]["response"]
    return [item["name"] for item in done["output"]]


async def watching(socket, tools) -> None:
    await begin(socket, tools=tools)
    await type_text(socket, "Tell me each time.")
    await see(socket, screen(0))
    await send(socket, "response.create")
    assert await called(socket) == []


def look(so: bool):
    return [reports("tell_what_is_so", ready=so)]


async def test_what_comes_back_is_reported_without_asking_the_model(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.GONE", 0)
    engine, tools = watched(look(False), look(True), tools=["ready"])
    engine.reflexes = True
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await watching(socket, tools)
        for picture, calls in ((200, ["ready"]), (0, []), (200, ["ready"]), (0, []), (200, ["ready"])):
            await see(socket, screen(picture))
            assert await called(socket) == calls
    assert len(engine.prompts) == 2


async def test_it_does_not_wait_for_an_answer_about_an_older_picture(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.GONE", 0)
    engine, tools = watched(look(False), look(True), [FOREVER], tools=["ready"])
    engine.reflexes = True
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await watching(socket, tools)
        await see(socket, screen(200))
        assert await called(socket) == ["ready"]
        await see(socket, screen(0))
        assert await called(socket) == []
        await see(socket, screen(100))  # the model takes forever over this one
        await until(socket, "response.created")
        await see(socket, screen(200))
        assert await called(socket) == []  # the answer that was stopped
        assert await called(socket) == ["ready"]


async def test_the_model_checks_what_was_only_likely_and_is_believed(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.GONE", 0)
    looks = [look(False)] * 4 + [look(True), look(False), look(False), look(True)]
    engine, tools = watched(*looks, tools=["ready"])
    engine.reflexes = True
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await watching(socket, tools)
        for clock in (50, 100, 150):
            await see(socket, screen(0, clock))
            assert await called(socket) == []
        await see(socket, screen(200, 200))
        assert await called(socket) == ["ready"]
        await see(socket, screen(0, 220))
        assert await called(socket) == []
        await see(socket, screen(200, 250))
        assert await called(socket) == ["ready"]  # at once
        assert await called(socket) == []  # and then the model says that it is not so
        checked = engine.prompts[-1][-1]["content"][0]["image_url"]["url"]
        assert checked.endswith(base64.b64encode(screen(200, 250)).decode())
        await see(socket, screen(200, 230))
        assert await called(socket) == ["ready"]
    assert len(engine.prompts) == 8


async def test_new_words_make_the_model_look_again(store, monkeypatch):
    engine, tools = watched(look(False), look(False), look(False), tools=["ready"])
    engine.reflexes = True
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await watching(socket, tools)
        await see(socket, screen(50))
        assert await called(socket) == []
        await type_text(socket, "Now watch for something else.")
        await see(socket, screen(0))
        assert await called(socket) == []
    assert len(engine.prompts) == 3


async def test_a_picture_that_can_not_be_compared_goes_to_the_model(store):
    engine, tools = watched(look(False), look(True), tools=["ready"])
    engine.reflexes = True
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await watching(socket, tools)
        await see(socket, b"not a picture")
        assert await called(socket) == ["ready"]
    assert json.dumps(engine.tools[0]) == '["tell_what_is_so"]'
