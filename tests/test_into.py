"""The conversations that `openpersist connect` puts into agents without a live connection of their own."""

import asyncio
import json
import shutil
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from service import serving
from test_conversation import FOREVER, Talker

from openpersist.into import chat

sys.modules["openpersist.into.openpersist_chat"] = chat  # its name in an agent
from openpersist.into import calls

sys.modules["openpersist.into.openpersist"] = calls

sys.modules["openpersist.into.base"] = SimpleNamespace(
    ProviderError=Exception, StreamTiming=object
)  # Freefall's own
from openpersist.client.tools import IN_PIXELS
from openpersist.into import freefall, opendive, transport


def said(role, content):
    return {"role": role, "content": content}


@pytest.fixture
async def ask(store):
    """Asks like an agent does, with the whole conversation every time."""
    chat._chats.clear()
    async with serving(engine := Talker(), store=store) as url:
        address = url.replace("ws", "http", 1).split("/realtime")[0]

        async def ask(*messages, most=100):
            conversation = chat.free_chat(address, "test")
            return "".join([piece async for piece in conversation.ask(messages, most)])

        ask.engine, ask.address = engine, address
        yield ask
        for conversation in chat._chats.get((address, "test", ""), []):
            conversation._leave()


@pytest.mark.parametrize(
    ("model", "space"),
    [("gemma-4-12b", "norm1000"), ("Qwen/Qwen3.5-4B", "norm1000"), ("qwen4-35b-a3b", "pixels")],
)
def test_freefall_asks_each_model_for_places_as_it_gives_them(model, space):
    assert freefall.OpenAIRealtime(model, base_url="").coordinate_space == space
    assert freefall.IN_PIXELS == IN_PIXELS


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


PICTURE = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


def seen(text):
    return said(
        "user", [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": PICTURE}}]
    )


@pytest.fixture
async def from_javascript(store, tmp_path):
    """The same in JavaScript, where a session is also kept when the agent shortens what is old."""
    node = shutil.which("node")
    if not node:
        pytest.skip("needs Node")
    ours = Path(chat.__file__).with_name("chat.mjs").read_text()
    async with serving(engine := Talker(), store=store) as url:
        address = url.split("/v1/realtime")[0]
        (tmp_path / "chat.mjs").write_text(ours.replace("<WS>", address).replace("<MODEL>", "test"))

        async def ask(*conversations):
            command = (
                node,
                Path(__file__).with_name("chat.mjs"),
                tmp_path / "chat.mjs",
                address.replace("ws", "http", 1),
            )
            agent = await asyncio.create_subprocess_exec(*command, stdin=-1, stdout=-1)
            out, _ = await asyncio.wait_for(agent.communicate(json.dumps(conversations).encode()), 30)
            return json.loads(out)

        ask.engine = engine
        yield ask


async def test_an_agent_may_shorten_what_is_old(from_javascript):
    from_javascript.engine.answers = [["One."], ["Two."], ["Three."]]
    first, one = seen("Press Export"), said("assistant", "One.")
    answers = await from_javascript(
        [first],
        [said("user", "[picture left out]\n\nPress Export"), one, seen("Now?")],
        [said("user", "They wanted an export"), one, said("user", "Now?")],
    )
    assert answers["said"] == ["One.", "Two.", "Three."]
    assert answers["other"] >= 400  # a request that is not a question goes to the server as it is
    _, second, third = (str(prompt) for prompt in from_javascript.engine.prompts)
    assert "Press Export" in second and "left out" not in second and second.count("image_url") <= 2
    assert "They wanted an export" in third and "Press Export" not in third


async def test_the_same_picture_again_does_not_hide_what_was_done(from_javascript):
    from_javascript.engine.answers = [["Click."], ["Two."]]
    await from_javascript(
        [seen("Press Export")], [said("user", "Press Export"), said("assistant", "Clicked."), seen("Now?")]
    )
    last = str(from_javascript.engine.prompts[-1])
    assert "Clicked." in last and "Now?" in last


PRESS = {"type": "function", "function": {"name": "press", "parameters": {"type": "object"}, "strict": True}}


@pytest.fixture
async def client(store):
    """What takes the place of OpenAI's client in Python."""
    async with serving(engine := Talker(), store=store) as url:
        client = calls.Client(url.replace("ws", "http", 1).split("/realtime")[0], "test")
        client.engine = engine

        async def ask(*messages, tools=(PRESS,)):
            asked = {"model": "test", "messages": messages, "tools": tools}
            answer = await asyncio.to_thread(client.chat.completions.create, **asked)
            return answer.choices[0]

        client.ask = ask
        yield client
        if client.session.socket:
            client.session.loop.call_soon_threadsafe(client.session._leave)


def called(call):
    function = {"name": call.function.name, "arguments": call.function.arguments}
    return said("assistant", None) | {
        "tool_calls": [{"id": call.id, "type": "function", "function": function}]
    }


async def test_functions_are_called_and_their_results_come_back(client):
    client.engine.answers = [[[{"name": "press", "arguments": "{}"}]], ["Done."], ["Yes."]]
    first = [said("system", "Help."), seen("Press Export")]
    choice = await client.ask(*first)
    assert choice.finish_reason == "tool_calls"
    [call] = choice.message.tool_calls
    socket, held = client.session.socket, client.session.held[0]["id"]
    result = said("tool", "Pressed.") | {"tool_call_id": call.id}
    choice = await client.ask(*first, called(call), result, seen("Screen now"))
    assert (choice.message.content, choice.finish_reason) == ("Done.", "stop")
    # Its old pictures are words now, and the session still knows what it said.
    old = said(
        "user", [*seen("Press Export")["content"][:1], {"type": "text", "text": "[older one removed]"}]
    )
    more = called(call), result, seen("Screen now"), said("assistant", "Done."), said("user", "Sure?")
    assert (await client.ask(first[0], old, *more)).message.content == "Yes."
    assert client.session.socket is socket and client.session.held[0]["id"] == held
    last = str(client.engine.prompts[-1])
    assert "Pressed." in last and "Sure?" in last and "older one" not in last and "You called" not in last


async def test_calls_from_before_a_break_are_told_in_words(client):
    client.engine.answers = [["Done."]]
    call = calls.SimpleNamespace(id="call_1", function=calls.SimpleNamespace(name="press", arguments="{}"))
    result = said("tool", "Pressed.") | {"tool_call_id": "call_1"}
    await client.ask(said("user", "Press Export"), called(call), result)
    last = str(client.engine.prompts[-1])
    assert "You called press with {}" in last and "The result of your call: Pressed." in last


async def test_what_a_stopped_answer_wrote_is_gone(client):
    client.engine.answers = [["Half ", FOREVER], ["Whole."]]
    answer = client.chat.completions.create(messages=[said("user", "a")], stream=True)
    assert (await asyncio.to_thread(next, answer)).choices[0].delta.content == "Half "
    answer.close()
    assert (await client.ask(said("user", "a"), said("user", "b"))).message.content == "Whole."
    assert "Half" not in str(client.engine.prompts[-1])
    assert len(client.engine.prompts) == 2


async def test_what_a_stopped_answer_wrote_is_gone_in_javascript(from_javascript):
    from_javascript.engine.answers = [["Half ", FOREVER], ["Whole."]]
    answers = await from_javascript({"stop": [said("user", "a")]}, [said("user", "a"), said("user", "b")])
    assert answers["said"] == ["Half ", "Whole."]
    assert "Half" not in str(from_javascript.engine.prompts[-1])


@pytest.mark.parametrize("written", [[], ["Half "]])
async def test_an_answer_can_be_stopped_while_the_model_is_silent(ask, written):
    ask.engine.answers = [[*written, FOREVER], ["Whole."]]

    async def wait():
        async for _ in chat.free_chat(ask.address, "test").ask([said("user", "a")]):
            pass

    waiting = asyncio.create_task(wait())
    await asyncio.sleep(0.3)
    waiting.cancel()
    await asyncio.wait([waiting], timeout=5)
    assert waiting.cancelled()
    assert await asyncio.wait_for(ask(said("user", "b")), 5) == "Whole."
    assert len(conversations(ask)) == 1


@pytest.fixture
async def server(store, monkeypatch):
    calls._sessions.clear()
    async with serving(engine := Talker(), store=store) as url:
        address = url.replace("ws", "http", 1).split("/v1/")[0]
        monkeypatch.setattr(transport, "SERVER", address)
        yield engine, address


CLICK = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
TOOL = {"type": "function", "function": {"name": "click", "description": "Click.", "parameters": CLICK}}


def click(name="click"):
    return [{"name": name, "arguments": '{"x": 5}'}]


def request(text, **more):
    return {"model": "test", "messages": [said("system", "Help."), said("user", text)], **more}


def pieces(lines):
    data = [line.removeprefix("data: ") for line in lines if line]
    assert data.pop() == "[DONE]"
    return [json.loads(line) for line in data]


async def test_a_client_of_httpx_asks_in_a_session(server):
    engine, address = server
    engine.answers = [["One ", "two."], [click()], ["Three."]]
    async with httpx.AsyncClient(mounts=transport.live(httpx.AsyncClient)) as client:
        url = f"{address}/v1/chat/completions"
        asked = request("a", stream=True, stream_options={"include_usage": True})
        async with client.stream("POST", url, json=asked) as answer:
            assert answer.headers["Content-Type"] == "text/event-stream"
            *chunks, end, used = pieces([line async for line in answer.aiter_lines()])
        assert "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks) == "One two."
        assert end["choices"][0]["finish_reason"] == "stop"
        assert used["choices"] == [] and "total_tokens" in used["usage"]
        whole = (await client.post(url, json=request("a", tools=[TOOL]))).json()
        [choice] = whole["choices"]
        assert choice["finish_reason"] == "tool_calls"
        assert choice["message"]["tool_calls"][0]["function"] == {"name": "click", "arguments": '{"x": 5}'}
        refused = await client.post(url, json=request("a") | {"model": "other"})
        assert refused.status_code == 404
        assert "has no model called other" in refused.json()["error"]["message"]
        # Everything else goes where it went before.
        assert (await client.get(f"{address}/v1/models")).status_code == 200


async def test_a_client_of_httpx_without_async_asks_too(server):
    engine, address = server
    engine.answers = [["One ", "two."], ["Three."]]

    def ask():
        with httpx.Client(mounts=transport.live(httpx.Client)) as client:
            url = f"{address}/v1/chat/completions"
            with client.stream("POST", url, json=request("a", stream=True)) as answer:
                chunks = pieces(answer.iter_lines())
            whole = client.post(url, json=request("b")).json()
        return "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks), whole

    text, whole = await asyncio.to_thread(ask)
    assert text == "One two."
    assert whole["choices"][0]["message"]["content"] == "Three."


async def test_an_answer_in_a_form_is_the_arguments_of_a_call(server):
    engine, address = server
    engine.answers = [[click("answer")]]
    form = {"type": "json_schema", "json_schema": {"name": "place", "schema": CLICK}}
    async with httpx.AsyncClient(mounts=transport.live(httpx.AsyncClient)) as client:
        answer = await client.post(f"{address}/v1/chat/completions", json=request("a", response_format=form))
    assert json.loads(answer.json()["choices"][0]["message"]["content"]) == {"x": 5}
    assert engine.tools == [["answer"]]


async def test_opendive_hands_its_task_to_a_session(server):
    engine, address = server
    engine.answers = [["Look. ", click()], ["Done."]]
    tool = {"type": "function", "name": "click", "description": "Click.", "parameters": CLICK}
    task = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Export."}]}

    def ask(*items):
        body = {"model": "test", "instructions": "Help.", "input": [task, *items], "tools": [tool]}
        headers = {"Authorization": "Bearer key"}
        sent = urllib.request.Request(f"{address}/v1/responses", json.dumps(body).encode(), headers)
        [event] = opendive.opened(sent, 9).read().removeprefix(b"data: ").splitlines()[:1]
        return json.loads(event)["response"]["output"]

    text, call = await asyncio.to_thread(ask)
    assert text["content"][0]["text"] == "Look. "
    assert (call["name"], call["arguments"]) == ("click", '{"x": 5}')
    result = {"type": "function_call_output", "call_id": call["call_id"], "output": "Clicked."}
    [done] = await asyncio.to_thread(ask, call, result)
    assert done["content"][0]["text"] == "Done."
    assert "Clicked." in str(engine.prompts[-1])
