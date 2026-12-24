"""A session picks up where it stopped, and no action is carried out twice."""

import asyncio
import json

import pytest
from answers import DONE, click
from service import ScriptedEngine, answer, begin, receive, send, serving, show
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from openpersist.client import live
from openpersist.server.store import TakenOver

GONE = "00000000-0000-0000-0000-000000000000"


def seen(engine) -> str:
    """The text of the newest prompt."""
    return json.dumps(engine.decisions[-1])


async def test_a_new_server_knows_what_happened(store):
    engine = ScriptedEngine(click(10, 20))
    async with serving(engine, store=store) as url, connect(url) as socket:
        session_id = await begin(socket, "first goal")
        await show(socket, "one")
        await answer(socket, await receive(socket))
        await send(socket, "session.update", session={"instructions": "second goal"})
        assert (await receive(socket))["type"] == "session.updated"

    engine = ScriptedEngine()
    async with serving(engine, store=store) as url, connect(f"{url}&session={session_id}") as socket:
        session = (await receive(socket))["session"]
        assert (session["id"], session["instructions"]) == (session_id, "second goal")
        assert session["unconfirmed_call"] is None
        await show(socket, "two")
        assert (await receive(socket))["type"] == "response.done"
    assert "Task: second goal" in seen(engine)
    assert "Result of your action click" in seen(engine)
    assert '"done"' in engine.patterns[0]  # an action has worked, so the task can be over


@pytest.mark.parametrize(("report", "told"), [(None, "unknown. The connection broke"), ("ok", "20}: ok")])
async def test_an_unconfirmed_action_is_not_sent_again(store, report, told):
    engine = ScriptedEngine(click(10, 20))
    async with serving(engine, store=store) as url:
        async with connect(url) as socket:
            session_id = await begin(socket)
            await show(socket, "one")
            call = await receive(socket)
        async with connect(f"{url}&session={session_id}") as socket:
            unconfirmed = (await receive(socket))["session"]["unconfirmed_call"]
            assert unconfirmed["call_id"] == call["call_id"]
            if report:
                await answer(socket, call, report)
            await show(socket, "two")
            assert (await receive(socket))["type"] == "response.done"
    assert told in seen(engine).replace("\\", "")
    assert [kind for kind, _ in await store.events(session_id)] == ["goal", "action", "result"]


async def test_the_newest_connection_wins(store):
    engine = ScriptedEngine()
    async with serving(engine, store=store, max_sessions=1) as url, connect(url) as old:
        session_id = await begin(old)
        async with connect(f"{url}&session={session_id}") as new:
            assert (await receive(new))["session"]["id"] == session_id
            with pytest.raises(ConnectionClosed) as closed:
                await receive(old)
            assert closed.value.rcvd.code == 4001
            await show(new, "one")
            assert (await receive(new))["type"] == "response.done"


async def test_a_stale_server_can_no_longer_add_to_a_session(store):
    old = await store.create("test")
    new = await store.take(old.id)
    with pytest.raises(TakenOver):
        await old.add("action", {})
    await new.add("goal", {"text": "x"})
    assert len(await store.events(old.id)) == 1


@pytest.mark.parametrize("session_id", ["nonsense", GONE])
async def test_an_unknown_session_is_refused(store, session_id):
    async with serving(ScriptedEngine(), store=store) as url:
        with pytest.raises(InvalidStatus, match="404"):
            await connect(f"{url}&session={session_id}")


class CountingBrowser:
    """A page that changes with each press. `on_act` runs in the middle of a press."""

    def __init__(self, on_act):
        self.on_act, self.presses = on_act, []

    async def picture(self):
        return f"screen after {len(self.presses)} presses".encode()

    async def risk(self, name, arguments):
        return None

    async def act(self, name, arguments):
        self.presses.append(arguments)
        await self.on_act()


async def test_the_client_comes_back_after_the_server_dies_during_a_press(store, monkeypatch):
    monkeypatch.setattr(live, "SETTLE", 0)
    engine = ScriptedEngine(click(10, 20), click(500, 500), DONE)
    servers = [serving(engine, store=store)]
    url = await servers[0].__aenter__()
    port = int(url.split(":")[2].split("/")[0])

    async def restart():
        await servers.pop().__aexit__(None, None, None)
        await asyncio.sleep(0.5)
        servers.append(serving(engine, store=store, port=port))
        await servers[0].__aenter__()

    browser, log = CountingBrowser(restart), []
    try:
        run = live.run(browser, "a goal", f"ws://127.0.0.1:{port}", "test", None, log.append)
        session_id = await asyncio.wait_for(run, 20)
    finally:
        await servers.pop().__aexit__(None, None, None)
    assert browser.presses == [{"x": 10, "y": 20}, {"x": 500, "y": 500}]
    assert sum("connection lost" in line for line in log) >= 2
    kinds = [kind for kind, _ in await store.events(session_id)]
    assert kinds == ["goal", "action", "result", "action", "result", "action", "result"]


async def test_the_client_gives_up_when_the_server_never_was_there():
    with pytest.raises(OSError):
        await live.run(CountingBrowser(None), "a goal", "ws://127.0.0.1:1", "test", None)
