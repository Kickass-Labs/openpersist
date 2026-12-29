"""Calls that are given out while the model is still writing the rest of its answer."""

import asyncio
import json

import pytest
from service import answer, receive, send, serving
from test_client import place
from test_conversation import FOREVER, Talker, begin, press, sound, speak, type_text, until
from websockets.asyncio.client import connect

import openpersist
from openpersist.server.engine import Piece, TooLong, Unavailable, Usage

DONE = "response.function_call_arguments.done"


class Slow(Talker):
    """Goes on after a call only when it is told to."""

    def __init__(self, *answers):
        super().__init__(*answers)
        self.go = asyncio.Event()

    async def stream(self, *args, **options):
        async for part in super().stream(*args, **options):
            if part == "go":
                await self.go.wait()
            else:
                yield part


def pieces(*buttons, first=0):
    return [Piece(i, "press", json.dumps({"button": button})) for i, button in enumerate(buttons, first)]


def whole(*buttons):
    return [call for button in buttons for call in press(button)]


def buttons(events):
    return [json.loads(e["arguments"])["button"] for e in events if e["type"] == DONE]


def output(events):
    return [json.loads(i["arguments"])["button"] for i in events[-1]["response"]["output"] if "name" in i]


def called(message):
    return [json.loads(call["function"]["arguments"])["button"] for call in message["tool_calls"]]


async def ask(socket):
    await begin(socket)
    await type_text(socket, "Press them.")
    await send(socket, "response.create")


async def test_a_call_can_be_carried_out_before_the_next_one_is_written(store):
    engine = Slow(["On it.", *pieces("A"), "go", *pieces("B", first=1), whole("A", "B")], ["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await ask(socket)
        events = await until(socket, DONE)
        types = [e["type"] for e in events]
        assert types.index("response.output_text.done") < types.index(DONE)  # in the order they were written
        await answer(socket, events[-1], "A is pressed")
        await until(socket, "conversation.item.done")  # of the call
        assert (await until(socket, "conversation.item.done"))[-1]["item"]["output"] == "A is pressed"
        engine.go.set()
        events = await until(socket, "response.done")
        assert buttons(events) == ["B"]
        assert events[-1]["response"]["status"] == "completed"
        assert [i["type"] for i in events[-1]["response"]["output"]] == [
            "message",
            "function_call",
            "function_call",
        ]
        await answer(socket, next(e for e in events if e["type"] == DONE), "B is pressed")
        await send(socket, "response.create")
        await until(socket, "response.done")
    _, asked, calls, one, two = engine.prompts[1]
    assert asked["content"][0]["text"] == "Press them."
    assert (calls["content"], called(calls)) == ("On it.", ["A", "B"])
    assert [one["content"], two["content"]] == ["A is pressed", "B is pressed"]


async def test_an_answer_asked_for_too_soon_waits_for_all_calls(store):
    engine = Slow([*pieces("A"), "go", *pieces("B", first=1), whole("A", "B")], ["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await ask(socket)
        await answer(socket, (await until(socket, DONE))[-1])
        await send(socket, "response.create")
        engine.go.set()
        events = await until(socket, "response.done")
        await asyncio.sleep(0.05)
        assert len(engine.prompts) == 1
        await answer(socket, next(e for e in events if e["type"] == DONE))
        assert (await until(socket, "response.done"))[-1]["response"]["output"][0]["content"]
    assert len(engine.prompts) == 2


@pytest.mark.parametrize("trouble", ["wrong", "away"])
async def test_what_goes_wrong_behind_a_call_does_not_take_it_back(store, trouble):
    """The model then sees only its good call, and writes the other one again."""
    broken = Piece(1, "press", '{"knob": 1}' if trouble == "wrong" else '{"butt')
    end = [[*press("A"), {"name": "press", "arguments": '{"knob": 1}'}]]
    engine = Talker(
        [*pieces("A"), broken, *(end if trouble == "wrong" else [Unavailable("gone")])], [whole("B")]
    )
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await ask(socket)
        events = await until(socket, "response.done")
        assert buttons(events) == output(events) == ["A"]
        assert events[-1]["response"]["status"] == "completed"
        ends = [e["item"]["status"] for e in events if e["type"] == "response.output_item.done"]
        assert ends == ["completed", "incomplete"]
        await answer(socket, next(e for e in events if e["type"] == DONE), "ok")
        await send(socket, "response.create")
        assert buttons(await until(socket, "response.done")) == ["B"]
    assert len(engine.prompts) == 2
    assert called(engine.prompts[1][-2]) == ["A"]


async def test_an_answer_that_gets_too_long_keeps_its_complete_calls(store):
    engine = Talker([*pieces("A"), Piece(1, "press", '{"butt'), Usage(5, 0, 9), TooLong("too long")])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await ask(socket)
        events = await until(socket, "response.done")
    assert (events[-1]["response"]["status"], output(events)) == ("incomplete", ["A"])


@pytest.mark.parametrize("why", ["client_cancelled", "turn_detected"])
async def test_a_stopped_answer_says_which_calls_were_given_out(store, why):
    engine = Talker([*pieces("A"), Piece(1, "press", '{"butt'), FOREVER], ["Fine."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await ask(socket)
        call = (await until(socket, DONE))[-1]
        await until(socket, "response.function_call_arguments.delta")
        if why == "client_cancelled":
            await send(socket, "response.cancel")
        else:
            await speak(socket, sound(0.4, loud=False) + sound(1))
        events = await until(socket, "response.done")
        response = events[-1]["response"]
        assert (response["status"], response["status_details"]["reason"]) == ("cancelled", why)
        assert output(events) == ["A"]
        if why == "client_cancelled":
            await answer(socket, call, "ok")
            await send(socket, "response.create")
            await until(socket, "response.done")
            assert called(engine.prompts[1][-2]) == ["A"]


async def test_the_same_call_once_more_waits_for_the_end(store):
    """GLM-4.6V-Flash writes the same call until it is cut off, and means only the first."""
    engine = Slow([*pieces("A", "A", "B"), "go", whole("A")], [])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await ask(socket)
        events = await until(socket, DONE)
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.1):
                await until(socket, DONE)
        engine.go.set()
        events += await until(socket, "response.done")
    assert buttons(events) == output(events) == ["A"]


async def test_pressing_the_same_thing_twice_still_works(store):
    engine = Talker([*pieces("A", "A"), whole("A", "A")])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await ask(socket)
        events = await until(socket, "response.done")
    assert buttons(events) == output(events) == ["A", "A"]


async def test_with_one_call_at_a_time_no_second_one_gets_out(store):
    engine = Talker([*pieces("A", "B"), whole("A", "B")])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket, parallel_tool_calls=False)
        await send(socket, "response.create")
        events = await until(socket, "response.done")
    assert buttons(events) == output(events) == ["A"]


async def test_empty_arguments_may_still_become_more(store):
    tool = {"type": "function", "name": "scroll", "description": "Scrolls"}
    tool["parameters"] = {"type": "object", "properties": {"down": {"type": "boolean"}}}
    engine = Slow([Piece(0, "scroll", "{}"), "go", [{"name": "scroll", "arguments": "{}"}]])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket, tools=[tool])
        await send(socket, "response.create")
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.1):
                await until(socket, DONE)
        engine.go.set()
        assert (await until(socket, DONE))[-1]["arguments"] == "{}"


async def test_words_behind_a_call_are_kept_as_an_item_of_their_own(store):
    engine = Talker(["First.", *pieces("A"), "\n", "Then.", whole("A")], ["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await ask(socket)
        events = await until(socket, "response.done")
        said = [i["content"][0]["text"] for i in events[-1]["response"]["output"] if "content" in i]
        assert said == ["First.", "Then."]
        await answer(socket, next(e for e in events if e["type"] == DONE), "ok")
        await send(socket, "response.create")
        await until(socket, "response.done")
    then, calls, result = engine.prompts[1][-3:]
    assert (then["content"], calls["content"], called(calls)) == ("Then.", "First.", ["A"])
    assert result["role"] == "tool"


async def test_a_newer_picture_does_not_take_a_call_back(store):
    engine = Slow([whole("A")], [*pieces("B"), "go", *pieces("C", first=1), whole("B", "C")])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await ask(socket)
        await answer(socket, next(e for e in await until(socket, "response.done") if e["type"] == DONE))
        await send(socket, "response.create")
        await until(socket, DONE)
        picture = {"type": "input_image", "image_url": "data:image/jpeg;base64,two"}
        await send(
            socket,
            "conversation.item.create",
            item={"type": "message", "role": "user", "content": [picture]},
        )
        await until(socket, "conversation.item.done")
        engine.go.set()
        assert output(await until(socket, "response.done")) == ["B", "C"]
    assert len(engine.prompts) == 2


async def test_after_a_break_in_the_middle_the_calls_given_out_are_known(store):
    engine = Slow([*pieces("A"), *pieces("B", first=1), "go"], ["Done."])
    async with serving(engine, store=store, app="") as url:
        async with connect(url) as socket:
            session = (await begin(socket))["id"]
            await type_text(socket, "Press them.")
            await send(socket, "response.create")
            first = (await until(socket, DONE))[-1]
            await answer(socket, first, "A is pressed")
            await until(socket, DONE)
            while (await receive(socket)).get("item", {}).get("type") != "function_call_output":
                pass
        async with connect(f"{url}&session={session}") as socket:
            [left] = (await receive(socket))["session"]["unconfirmed_calls"]
            assert json.loads(left["arguments"]) == {"button": "B"}
            await answer(socket, left, "B is pressed")
            await send(socket, "response.create")
            await until(socket, "response.done")
    calls, one, two = engine.prompts[1][-3:]
    assert called(calls) == ["A", "B"]
    assert [one["content"], two["content"]] == ["A is pressed", "B is pressed"]


async def test_a_call_that_the_app_deletes_at_once_does_not_disturb_the_next(store):
    engine = Slow([*pieces("A"), "go", *pieces("B", first=1), whole("A", "B")], ["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await ask(socket)
        call = (await until(socket, DONE))[-1]
        await send(socket, "conversation.item.delete", item_id=call["item_id"])
        await until(socket, "conversation.item.deleted")
        engine.go.set()
        events = await until(socket, "response.done")
        await answer(socket, next(e for e in events if e["type"] == DONE), "ok")
        await send(socket, "response.create")
        await until(socket, "response.done")
    assert called(engine.prompts[1][-2]) == ["B"]


async def test_the_client_carries_out_a_call_while_the_next_is_written(store):
    engine = Slow([*pieces("A"), "go", *pieces("B", first=1), whole("A", "B")], ["Done."])
    pressed = []

    def press(button: str) -> str:
        """Press a button"""
        pressed.append(button)
        engine.go.set()  # the model only goes on once the first was carried out
        return "ok"

    async with (
        serving(engine, store=store, app="") as url,
        openpersist.connect("test", server=place(url), tools=[press]) as live,
        asyncio.timeout(5),
    ):
        assert await live.ask("Press them") == "Done."
    assert pressed == ["A", "B"]
    assert len(engine.prompts) == 2


async def test_stop_also_calls_off_what_has_not_begun(store):
    engine = Talker([*pieces("A", "B"), FOREVER], ["Fine."])
    pressed, stopped = [], asyncio.Event()

    async def press(button: str) -> str:
        """Press a button"""
        pressed.append(button)
        await live.stop()
        await stopped.wait()
        return "ok"

    async with (
        serving(engine, store=store, app="") as url,
        openpersist.connect("test", server=place(url), tools=[press]) as live,
        asyncio.timeout(5),
    ):
        assert await live.ask("Press them") == ""
        stopped.set()
        await asyncio.sleep(0.1)
        assert len(engine.prompts) == 1  # nobody asked it to go on
        assert await live.ask("And now?") == "Fine."
    assert pressed == ["A"]
    assert [m["content"] for m in engine.prompts[1] if m["role"] == "tool"] == [
        "ok",
        "not carried out: the app stopped this answer",
    ]
