"""Functions that report something the model sees, and are called once each time that becomes true."""

import asyncio
import json

from service import answer, receive, send, serving, show
from test_client import place
from test_conversation import WAIT, Talker, begin, press, the_call, type_text, until
from websockets.asyncio.client import connect

import openpersist


def reports(name, **arguments):
    return [{"name": name, "arguments": json.dumps(arguments)}]


def watched(*looks, tools=("arrived",), **more):
    """What a session with functions that report something gets, for the calls that the model makes at each look."""
    tools = [{"type": "function", "name": name, "once": True, **more} for name in tools]
    return Talker(*looks), tools


async def look(socket, picture):
    """What the app hears of a look at a new picture."""
    await show(socket, picture)
    return [
        (item["name"], json.loads(item["arguments"]))
        for item in (await until(socket, "response.done"))[-1]["response"]["output"]
    ]


async def test_something_that_is_reported_at_each_look_is_told_once_each_time_it_begins(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.GONE", 0.2)
    here, empty = [reports("tell_what_is_so", arrived=True)], [reports("tell_what_is_so", arrived=False)]
    engine, tools = watched(here, here, empty, here, empty, [WAIT], here)
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket, tools=tools)
        await type_text(socket, "Tell me each time someone comes.")
        await show(socket, "0")
        await send(socket, "response.create")
        call = the_call(await until(socket, "response.done"))
        assert await look(socket, "1") == []  # still there
        assert await look(socket, "2") == []
        assert await look(socket, "3") == []  # one look at which the model missed them
        assert await look(socket, "4") == []
        await asyncio.sleep(0.3)
        assert await look(socket, "5") == []
        assert await look(socket, "6") == [("arrived", {})]
        await answer(socket, call)  # a late result holds up nothing
        await until(socket, "conversation.item.done")
    assert engine.tools[0] == ["tell_what_is_so"]
    assert all(
        "tool_calls" not in json.dumps(prompt) for prompt in engine.prompts
    )  # it isn't shown its calls
    assert "Call tell_what_is_so with what is so in it." in json.dumps(engine.prompts[-1])


async def test_how_long_something_was_gone_does_not_depend_on_how_fast_the_model_is(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.GONE", 0.3)
    here, empty = [reports("tell_what_is_so", arrived=True)], [reports("tell_what_is_so", arrived=False)]
    engine, tools = watched(empty, here, empty, here, tools=["arrived"])
    stream, took = engine.stream, iter([0, 0, 0.35, 0])

    async def slowly(*args, **options):
        await asyncio.sleep(next(took))
        async for part in stream(*args, **options):
            yield part

    engine.stream = slowly
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket, tools=tools)
        await type_text(socket, "Tell me each time someone comes.")
        await show(socket, "0")
        await send(socket, "response.create")
        await until(socket, "response.done")
        assert await look(socket, "1") == [("arrived", {})]
        assert await look(socket, "2") == []
        assert await look(socket, "3") == [("arrived", {})]


async def test_what_is_reported_differs_by_its_fixed_choices(store):
    step = {"type": "object", "properties": {"step": {"enum": ["pour", "stir"]}, "why": {"type": "string"}}}
    engine, tools = watched(
        [reports("log", step="pour", why="a jug")],
        [reports("log", step="pour", why="hot water")],
        [reports("log", step="stir", why="a spoon")],
        tools=["log"],
        parameters=step,
    )
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket, tools=tools)
        await show(socket, "0")
        await send(socket, "response.create")
        await until(socket, "response.done")
        assert await look(socket, "1") == []
        assert await look(socket, "2") == [("log", {"step": "stir", "why": "a spoon"})]


async def test_it_goes_on_watching_for_reports_after_it_said_or_did_something(store):
    press_tool = {"type": "function", "name": "press"}
    engine, tools = watched(["Blue."], [press("a")])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket, tools=[*tools, press_tool])
        await type_text(socket, "What colour is the door? And tell me when someone comes.")
        await show(socket, "0")
        await send(socket, "response.create")
        await until(socket, "response.done")
        [(name, _)] = await look(socket, "1")
        assert name == "press"


async def test_it_starts_watching_with_the_first_picture_even_if_that_comes_after_the_first_answer(
    store, monkeypatch
):
    monkeypatch.setattr("openpersist.server.conversation.LOOK_AGAIN", 0.05)
    engine, tools = watched(["I will."], [reports("tell_what_is_so", arrived=True)])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket, tools=tools)
        await type_text(socket, "Tell me each time someone comes.")
        await send(socket, "response.create")
        await until(socket, "response.done")
        await asyncio.sleep(0.2)
        assert len(engine.prompts) == 1  # there is nothing to look at yet
        async with asyncio.timeout(5):
            assert await look(socket, "0") == [("arrived", {})]


async def test_a_report_without_a_result_is_named_after_a_break(store):
    engine, tools = watched([reports("tell_what_is_so", arrived=True)])
    async with serving(engine, store=store, app="") as url:
        async with connect(url) as socket:
            session = await begin(socket, tools=tools)
            await show(socket, "0")
            await send(socket, "response.create")
            call = the_call(await until(socket, "response.done"))
        async with connect(f"{url}&session={session['id']}") as socket:
            again = (await receive(socket))["session"]
            assert again["tools"][0]["once"] is True
            assert [c["call_id"] for c in again["unconfirmed_calls"]] == [call["call_id"]]
            await answer(socket, call)
            await until(socket, "conversation.item.done")
        async with connect(f"{url}&session={session['id']}") as socket:
            assert (await receive(socket))["session"]["unconfirmed_calls"] == []


async def test_a_python_function_can_be_marked(store):
    came = asyncio.Event()

    @openpersist.once
    async def arrived() -> str:
        """Someone is at the door."""
        came.set()
        return "noted"

    engine = Talker([reports("tell_what_is_so", arrived=True)], *[[WAIT]] * 20)
    async with (
        serving(engine, store=store, app="") as url,
        openpersist.connect("test", server=place(url), tools=[arrived]) as live,
    ):
        await live.see(b"a door")
        await live.answer()
        async with asyncio.timeout(5):
            await came.wait()
