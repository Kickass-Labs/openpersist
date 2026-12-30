"""Who may pick a session up again."""

import pytest
from service import Quiet, begin, look, receive, serving
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from openpersist.server.store import TakenOver

GONE = "00000000-0000-0000-0000-000000000000"


async def test_the_newest_connection_wins(store):
    engine = Quiet()
    async with serving(engine, store=store, max_sessions=1) as url, connect(url) as old:
        session_id = await begin(old)
        async with connect(f"{url}&session={session_id}") as new:
            assert (await receive(new))["session"]["id"] == session_id
            with pytest.raises(ConnectionClosed) as closed:
                await receive(old)
            assert closed.value.rcvd.code == 4001
            assert (await look(new, "one"))["type"] == "response.done"


async def test_a_stale_server_can_no_longer_add_to_a_session(store):
    old = await store.create("test")
    new = await store.take(old.id)
    with pytest.raises(TakenOver):
        await old.add("action", {})
    await new.add("goal", {"text": "x"})
    assert len(await store.events(old.id)) == 1


@pytest.mark.parametrize("session_id", ["nonsense", GONE])
async def test_an_unknown_session_is_refused(store, session_id):
    async with serving(Quiet(), store=store) as url:
        with pytest.raises(InvalidStatus, match="404"):
            await connect(f"{url}&session={session_id}")


async def test_a_session_of_the_old_browser_agent_is_refused_with_a_hint(store):
    old = await store.create("test", app="browser")
    async with serving(Quiet(), store=store) as url:
        for address in (f"{url}&app=browser", f"{url}&session={old.id}"):
            with pytest.raises(InvalidStatus, match="404") as refused:
                await connect(address)
            assert b"examples/browser.py" in refused.value.response.body
