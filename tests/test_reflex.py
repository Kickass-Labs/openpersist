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


def test_what_every_time_had_in_common_makes_it_likely_and_not_known():
    twice = [(screen(0, 0), NO), (screen(200, 50), YES), (screen(0, 100), NO), (screen(200, 150), YES)]
    once = learned(twice[0], twice[1], (screen(200, 150), YES))
    assert once.recall(read(screen(200, 250))) is None
    reflexes = learned(*twice)
    assert reflexes.recall(read(screen(200, 250))) == Likely(YES)
    assert reflexes.recall(read(screen(0, 250))) is None
    assert reflexes.recall(read(screen(100, 250))) is None


def test_one_look_between_two_screens_does_not_spoil_it():
    reflexes = learned(
        *[(screen(so * 200, 10 * i + 5 * so), {"ready": so}) for i in range(10) for so in (False, True)]
    )
    reflexes.learn(read(screen(0, 120)), YES)
    assert reflexes.recall(read(screen(200, 250))) == Likely(YES)


def test_a_guess_that_was_wrong_is_not_made_again():
    looks = [(screen(so * 200, 10 * i + 5 * so), {"ready": so}) for i in range(20) for so in (False, True)]
    reflexes = learned(*looks)
    guess = reflexes.recall(read(screen(200, 230)))
    assert guess == Likely(YES)
    reflexes.learn(read(screen(200, 230)), NO, guess)
    assert reflexes.recall(read(screen(200, 250))) is None


def test_screens_that_have_little_in_common_say_nothing():
    """Two that differ nearly everywhere agree on a few spots by chance."""
    noise = np.random.default_rng(1)
    pictures = noise.integers(0, 255, (5, 180, 320, 3), np.uint8)
    pictures[1:, :12, :40] = 0  # a spot that shows it, but is 0.008 of the picture
    pictures[2, :12, :40] = 200
    reflexes = Reflexes()
    reflexes.about("a job")
    for picture, so in zip(pictures[:4], (NO, YES, NO, YES), strict=True):
        reflexes.learn(picture, so)
    assert reflexes.recall(pictures[4]) is None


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
    looks = [look(False), look(True), look(False), look(True), look(False), look(False), look(True)]
    engine, tools = watched(*looks, tools=["ready"])
    engine.reflexes = True
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await watching(socket, tools)
        for status, clock, calls in ((200, 50, ["ready"]), (0, 100, []), (200, 150, ["ready"]), (0, 200, [])):
            await see(socket, screen(status, clock))
            assert await called(socket) == calls
        await see(socket, screen(200, 250))
        assert await called(socket) == ["ready"]  # at once
        assert await called(socket) == []  # and then the model says that it is not so
        checked = engine.prompts[-1][-1]["content"][0]["image_url"]["url"]
        assert checked.endswith(base64.b64encode(screen(200, 250)).decode())
        await see(socket, screen(200, 230))
        assert await called(socket) == ["ready"]
    assert len(engine.prompts) == 7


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
