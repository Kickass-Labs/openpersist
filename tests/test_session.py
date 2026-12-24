import asyncio
import json
import re

import pytest
from answers import DONE, click
from service import IMAGE, ScriptedEngine, answer, begin, receive, send, serving, show
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from openpersist.server.engine import EngineError, Reply


async def test_action_result_and_saved_events(store):
    engine = ScriptedEngine(click(10, 20))
    async with serving(engine, store=store) as url, connect(url) as socket:
        session_id = await begin(socket)
        await show(socket, "one")
        call = await receive(socket)
        assert (call["name"], json.loads(call["arguments"])) == ("click", {"x": 10, "y": 20})
        await show(socket, "stale")  # taken before the result, so it must not be decided on
        await answer(socket, call)
        await show(socket, "two")
        assert (await receive(socket))["type"] == "response.done"
    last = engine.decisions[-1][-1]["content"]
    assert "Result of your action click" in last[0]["text"]
    assert last[-1]["image_url"]["url"] == IMAGE + "two"
    assert "stale" not in json.dumps(engine.decisions)
    events = await store.events(session_id)
    assert [kind for kind, _ in events] == ["goal", "action", "result"]


async def test_long_session_is_trimmed(store):
    engine = ScriptedEngine()
    async with serving(engine, store=store) as url, connect(url) as socket:
        session_id = await begin(socket)
        for i in range(12):
            await show(socket, f"frame{i}")
            assert (await receive(socket))["type"] == "response.done"
    assert engine.notes >= 2
    assert max(json.dumps(d).count('image_url": {') for d in engine.decisions) <= 6
    assert "noted" in json.dumps(engine.decisions[-1])
    assert ("note", {"text": "noted"}) in await store.events(session_id)


@pytest.mark.parametrize(
    ("repeated", "times"),
    [
        (click(10, 20), 6),
        ('{"action": "type", "text": "Rome"}', 4),
        ('{"action": "scroll", "direction": "up"}', 10),
    ],
)
async def test_an_action_repeated_again_and_again_is_blocked(store, repeated, times):
    engine = ScriptedEngine(*[repeated] * times)
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        for i in range(times):
            await show(socket, f"frame{i}")
            call = await receive(socket)
            await answer(socket, call)
        await show(socket, "last")
        assert (await receive(socket))["type"] == "response.done"
    assert re.fullmatch(engine.patterns[times - 1], repeated)
    assert not re.fullmatch(engine.patterns[times], repeated)
    assert "Try something different" in json.dumps(engine.decisions[times])
    assert not re.fullmatch(engine.patterns[0], DONE)  # nothing has been done yet
    assert re.fullmatch(engine.patterns[1], DONE)


async def test_a_decision_for_the_old_goal_is_dropped(store):
    engine = ScriptedEngine()
    complete, goals = engine.complete, ["new goal"]

    async def slow(*args, **options):
        if goals:
            await send(socket, "session.update", session={"instructions": goals.pop()})
            await asyncio.sleep(0.2)  # until the service has it
            return Reply(click(10, 20))
        return await complete(*args, **options)

    engine.complete = slow
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, "old goal")
        await show(socket, "one")
        assert (await receive(socket))["type"] == "session.updated"
        assert (await receive(socket))["type"] == "response.done"
    prompt = json.dumps(engine.decisions[-1])
    assert "Task: new goal" in prompt and "old goal" not in prompt
    assert prompt.count('image_url": {') == 1


async def test_engine_failure_is_reported_once_and_the_session_goes_on(store):
    engine = ScriptedEngine(EngineError("model server unreachable"), EngineError("still unreachable"))
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "one")
        assert (await receive(socket))["error"]["type"] == "server_error"
        await show(socket, "two")
        while len(engine.decisions) < 2:
            await asyncio.sleep(0.02)
        await show(socket, "three")
        assert (await receive(socket))["type"] == "response.done"


@pytest.mark.parametrize(
    "message",
    [
        "not json",
        "[]",
        '{"type": "input_audio_buffer.append"}',
        '{"type": "session.update"}',
        '{"type": "input_image_buffer.append", "image": "data:image/jpeg;base64,x"}',
        '{"type": "conversation.item.create", "item": {"type": "function_call_output", "call_id": "x"}}',
    ],
)
async def test_bad_events_get_an_error_and_keep_the_session(store, message):
    async with serving(ScriptedEngine(), store=store) as url, connect(url) as socket:
        await receive(socket)
        await socket.send(message)
        assert (await receive(socket))["error"]["type"] == "invalid_request_error"
        await send(socket, "session.update", session={"instructions": "still here"})
        assert (await receive(socket))["type"] == "session.updated"


async def test_refusals(store):
    async with serving(ScriptedEngine(), store=store, max_sessions=1) as url:
        with pytest.raises(InvalidStatus, match="404"):
            await connect(url.replace("model=test", "model=other"))
        with pytest.raises(InvalidStatus, match="403"):
            await connect(url, origin="https://example.com")
        async with connect(url) as socket:
            await receive(socket)
            with pytest.raises(InvalidStatus, match="503"):
                await connect(url)


async def test_a_spot_that_does_nothing_is_blocked_until_the_screen_changes(store):
    press = click(10, 20)
    engine = ScriptedEngine(press, press)
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        for _ in range(2):
            await show(socket, "same")
            await answer(socket, await receive(socket), "done, but the screen did not change")
        for name in ("same", "changed"):
            await show(socket, name)
            assert (await receive(socket))["type"] == "response.done"
    assert [bool(re.fullmatch(p, press)) for p in engine.patterns] == [True, True, False, True]
