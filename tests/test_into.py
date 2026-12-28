"""The conversations that `openpersist connect` puts into agents without a live connection of their own."""

import asyncio

import pytest
from service import serving
from test_conversation import FOREVER, Talker

from openpersist.into import chat


def said(role, content):
    return {"role": role, "content": content}


@pytest.fixture
async def ask(store):
    """Asks like an agent does, with the whole conversation every time."""
    chat._chats.clear()
    async with serving(engine := Talker(), store=store, app="") as url:
        address = url.replace("ws", "http", 1).split("/realtime")[0]

        async def ask(*messages, most=100):
            conversation = chat.free_chat(address, "test")
            return "".join([piece async for piece in conversation.ask(messages, most)])

        ask.engine, ask.address = engine, address
        yield ask
        for conversation in chat._chats.get((address, "test", ""), []):
            conversation._leave()


def conversations(ask):
    return chat._chats[ask.address, "test", ""]


async def test_a_session_keeps_the_conversation(ask):
    ask.engine.answers = [["One."], ["Two."], ["Three."]]
    assert await ask(said("system", "Help."), said("user", "a")) == "One."
    [held] = conversations(ask)
    socket, first = held.socket, held.held[0][0]
    more = said("system", "Help."), said("user", "a"), said("assistant", "One."), said("user", "b")
    assert await ask(*more) == "Two."
    assert conversations(ask) == [held]
    assert held.socket is socket
    assert held.held[0][0] == first  # it was not sent again
    # What the agent has dropped is gone here too.
    assert await ask(said("system", "Be short."), said("user", "c")) == "Three."
    assert held.socket is socket
    last = str(ask.engine.prompts[-1])
    assert "Be short." in last and "'c'" in last and "One." not in last and "Two." not in last


async def test_a_question_after_an_abandoned_one_gets_its_own_answer(ask):
    ask.engine.answers = [["Half ", FOREVER], ["Whole."]]
    answer = chat.free_chat(ask.address, "test").ask([said("user", "a")])
    assert await anext(answer) == "Half "
    await answer.aclose()
    assert await ask(said("user", "b")) == "Whole."
    assert len(conversations(ask)) == 1


async def test_a_broken_connection_is_made_again(ask):
    ask.engine.answers = [["One."], ["Two."]]
    await ask(said("user", "a"))
    await conversations(ask)[0].socket.close()
    assert await ask(said("user", "a"), said("assistant", "One."), said("user", "b")) == "Two."
    assert "One." in str(ask.engine.prompts[-1])


async def test_two_questions_at_once_get_two_sessions(ask):
    ask.engine.answers = [["One."], ["Two."]]
    assert set(await asyncio.gather(ask(said("user", "a")), ask(said("user", "b")))) == {"One.", "Two."}
    assert len(conversations(ask)) == 2


async def test_a_text_may_be_longer_than_an_item(ask):
    ask.engine.answers = [["Read."]]
    assert await ask(said("system", "r" * 45_000), said("user", "u" * 45_000)) == "Read."
    prompt = str(ask.engine.prompts[-1])
    assert (prompt.count("rrrr"), prompt.count("uuuu")) == (45_000 // 4, 45_000 // 4)


async def test_an_agent_with_threads_can_ask_too(ask):
    ask.engine.answers = [["One ", "two."]]
    pieces = await asyncio.to_thread(lambda: list(chat.stream([said("user", "a")], ask.address, "test")))
    assert "".join(pieces) == "One two."


async def test_what_is_wrong_is_said_in_words(ask):
    with pytest.raises(chat.Failed, match="has no model called other") as e:
        await anext(chat.Chat(ask.address, "other").ask([said("user", "a")]))
    assert e.value.status == 404
    with pytest.raises(chat.Failed, match="Is openpersist running"):
        await anext(chat.Chat("http://127.0.0.1:9/v1", "test").ask([said("user", "a")]))
