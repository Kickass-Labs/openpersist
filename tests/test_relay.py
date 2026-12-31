"""An agent that knows nothing of breaks, a line that breaks, and what stands between them."""

import asyncio
import base64
import json
import random
import socket
from contextlib import asynccontextmanager, suppress
from types import SimpleNamespace
from urllib.request import urlopen

import pytest
from service import IMAGE, answer, receive, send, serving
from test_conversation import FOREVER, PRESS, Talker, press, sound
from test_voice import with_voice
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from openpersist.server import local
from openpersist.server.door import OneKey
from openpersist.server.relay import relaying

KEY = "a-key-that-is-long-enough"


class Line:
    """Between the relay and the server. It can be cut, and it can swallow what the server says."""

    def __init__(self, port):
        self.to, self.flows, self.down, self.silent = port, set(), False, False

    async def connection(self, reader, writer):
        if self.down:
            return writer.transport.abort()
        there, back = await asyncio.open_connection("127.0.0.1", self.to)
        both = writer, back
        self.flows.add(both)
        ways = [asyncio.create_task(w) for w in (self.go(reader, back), self.go(there, writer, True))]
        await asyncio.wait(ways, return_when=asyncio.FIRST_COMPLETED)
        self.flows.discard(both)
        for way in ways:
            way.cancel()
        for end in both:
            end.close()

    async def go(self, reader, writer, back=False):
        with suppress(OSError):
            while data := await reader.read(65_536):
                if not (back and self.silent):
                    writer.write(data)
                    await writer.drain()

    def cut(self):
        self.down, self.silent = True, False
        for flow in list(self.flows):
            for end in flow:
                end.transport.abort()

    def mend(self):
        self.down = False


@asynccontextmanager
async def beside(engine, store, **options):
    async with serving(engine, store=store) as address:
        line = Line(int(address.split(":")[2].split("/")[0]))
        async with await asyncio.start_server(line.connection, "127.0.0.1", 0, limit=2**24) as cable:
            port = cable.sockets[0].getsockname()[1]
            async with relaying(f"ws://127.0.0.1:{port}", 0, **options) as relay:
                here = relay.sockets[0].getsockname()[1]
                yield SimpleNamespace(
                    line=line, url=f"ws://127.0.0.1:{here}/v1/realtime?model=test", port=here
                )


async def until(socket, type, within=5):
    """Everything up to an event of this type."""
    seen = []
    async with asyncio.timeout(within):
        while not seen or seen[-1]["type"] != type:
            seen.append(json.loads(await socket.recv()))
    return seen


def text_of(events):
    return events[-1]["response"]["output"][0]["content"][0]["text"]


def kinds(events):
    return [event["type"] for event in events]


async def start(socket, **session):
    await receive(socket)
    await send(socket, "session.update", session={"tools": [PRESS], **session})
    await until(socket, "session.updated")


async def say(socket, text, **more):
    content = [{"type": "input_text", "text": text}]
    await send(
        socket, "conversation.item.create", item={"type": "message", "role": "user", "content": content}
    )
    await send(socket, "response.create", **more)


async def test_an_answer_that_was_being_written_is_finished_after_a_break(store):
    engine = Talker(["The kit", FOREVER], ["Done."])
    async with beside(engine, store) as here, connect(here.url) as agent:
        await start(agent)
        await say(agent, "Which room?", response={"metadata": {"turn": "7"}})
        before = await until(agent, "response.output_text.delta")
        here.line.cut()
        await asyncio.sleep(0.2)
        here.line.mend()
        after = await until(agent, "response.done")
    assert "session.created" not in kinds(after) and "response.created" not in kinds(after)
    begun = next(e for e in before if e["type"] == "response.created")["response"]
    done = after[-1]["response"]
    assert (done["id"], done["status"], done["metadata"]) == (begun["id"], "completed", {"turn": "7"})
    assert [item["content"][0]["text"] for item in done["output"]] == ["Done."]
    ended = [
        (e["output_index"], e["item"]["status"]) for e in after if e["type"] == "response.output_item.done"
    ]
    assert ended == [(0, "incomplete"), (1, "completed")]


async def test_a_call_that_the_line_swallowed_is_decided_again(store):
    """The screen may have changed since. The agent never knows of the first one."""
    engine = Talker([press("a")], [press("b")], ["Pressed."])
    async with beside(engine, store) as here, connect(here.url) as agent:
        await start(agent)
        here.line.silent = True
        await say(agent, "Press a", response={"metadata": {"turn": "1"}})
        await asyncio.sleep(0.3)
        here.line.cut()
        here.line.mend()
        events = await until(agent, "response.done")
        assert kinds(events).count("response.created") == 1
        [call] = [e for e in events if e["type"] == "response.function_call_arguments.done"]
        assert json.loads(call["arguments"]) == {"button": "b"}
        assert events[-1]["response"]["metadata"] == {"turn": "1"}
        assert "not carried out" not in str(events)
        assert "not carried out" in str(engine.prompts[1])
        await answer(agent, call)
        await send(agent, "response.create")
        assert text_of(await until(agent, "response.done")) == "Pressed."


async def test_words_that_the_line_swallowed_arrive_and_are_not_asked_for_again(store):
    engine = Talker(["All done."])
    async with beside(engine, store) as here, connect(here.url) as agent:
        await start(agent)
        here.line.silent = True
        await say(agent, "Are you done?")
        await asyncio.sleep(0.3)
        here.line.cut()
        here.line.mend()
        events = await until(agent, "response.done")
        assert "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta") == "All done."
        await asyncio.sleep(0.2)
    assert len(engine.prompts) == 1


async def test_the_words_of_a_spoken_answer_that_the_line_swallowed_arrive(store):
    engine = Talker(["All done."])
    with_voice(engine)
    async with beside(engine, store) as here, connect(here.url) as agent:
        await start(agent)
        await send(agent, "session.update", session={"output_modalities": ["audio"]})
        await until(agent, "session.updated")
        here.line.silent = True
        await say(agent, "Are you done?")
        await asyncio.sleep(0.5)
        here.line.cut()
        here.line.mend()
        events = await until(agent, "response.done")
    begun = next(e for e in events if e["type"] == "response.created")["response"]
    assert begun["output_modalities"] == ["audio"]
    words = [e["delta"] for e in events if e["type"] == "response.output_audio_transcript.delta"]
    assert "".join(words) == "All done." and "response.output_text.delta" not in kinds(events)
    assert len(engine.prompts) == 1


async def test_what_the_agent_sends_without_a_line_arrives_later(store):
    engine = Talker([press("a")], ["Pressed."])
    async with beside(engine, store) as here, connect(here.url) as agent:
        await start(agent)
        await say(agent, "Press a")
        events = await until(agent, "response.done")
        here.line.cut()
        await asyncio.sleep(0.1)
        await answer(agent, events[-1]["response"]["output"][0], "it worked")
        await say(agent, "And now?")
        here.line.mend()
        await until(agent, "response.done")
    assert "it worked" in str(engine.prompts[-1]) and "And now?" in str(engine.prompts[-1])
    assert str(engine.prompts[-1]).count("Press a'") == 1


@pytest.mark.parametrize("cut_after", [0.1, 0.6])
async def test_what_is_said_during_a_break_is_heard(store, cut_after):
    engine = Talker(["I heard."])
    async with beside(engine, store) as here, connect(here.url) as agent:
        await start(agent)

        async def speak(seconds, loud=True):
            for _ in range(round(seconds / 0.05)):
                await send(
                    agent, "input_audio_buffer.append", audio=base64.b64encode(sound(0.05, loud)).decode()
                )
                await asyncio.sleep(0.01)

        await speak(cut_after)
        await asyncio.sleep(0.1)
        here.line.cut()
        await speak(1)
        here.line.mend()
        await speak(1)
        await speak(1, loud=False)
        events = await until(agent, "response.done")
    assert kinds(events).count("input_audio_buffer.speech_started") == 1
    assert kinds(events).count("input_audio_buffer.committed") == 1
    heard = {e["item_id"] for e in events if e["type"].startswith("input_audio_buffer.speech")}
    assert len(heard) == 1
    words = next(e for e in events if e["type"].endswith("transcription.completed"))
    assert words["item_id"] in heard
    assert words["usage"]["seconds"] > cut_after + 1.8


@pytest.mark.parametrize("swallowed", ["the words", "the end"])
async def test_what_was_heard_and_answered_is_not_heard_again(store, swallowed):
    """The line falls silent after the recording was complete, or before the agent knew that."""
    engine = Talker(["I heard."])
    async with beside(engine, store) as here, connect(here.url) as agent:
        await start(agent)

        async def speak(seconds, loud=True):
            for _ in range(round(seconds / 0.05)):
                await send(
                    agent, "input_audio_buffer.append", audio=base64.b64encode(sound(0.05, loud)).decode()
                )
                await asyncio.sleep(0.01)

        await speak(1)
        before = await until(agent, "input_audio_buffer.speech_started")
        here.line.silent = swallowed == "the end"
        await speak(1, loud=False)
        if swallowed == "the words":
            before += await until(agent, "input_audio_buffer.committed")
            here.line.silent = True
        async with asyncio.timeout(5):
            while not engine.prompts:
                await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)
        here.line.cut()
        here.line.mend()
        events = before + await until(agent, "response.done")
        with suppress(TimeoutError):
            events += await until(agent, "response.done", within=1)
        await asyncio.sleep(0.3)
    assert len(engine.prompts) == 1
    assert kinds(events).count("response.done") == 1 and text_of(events) == "I heard."
    assert kinds(events).count("input_audio_buffer.committed") == 1


@pytest.mark.parametrize("as_message", [True, False])
async def test_the_newest_picture_is_shown_again(store, as_message):
    engine = Talker([press("a")], ["Pressed."], ["Gone."])
    async with beside(engine, store) as here, connect(here.url) as agent:
        await start(agent)
        if as_message:
            content = [{"type": "input_image", "image_url": IMAGE + "new"}]
            item = {"type": "message", "role": "user", "id": "mine", "content": content}
            await send(agent, "conversation.item.create", item=item)
        else:
            await send(agent, "input_image_buffer.append", image=IMAGE + "new")
        await say(agent, "Press a")
        events = await until(agent, "response.done")
        here.line.cut()
        here.line.mend()
        await asyncio.sleep(0.5)
        await answer(agent, events[-1]["response"]["output"][0])
        await send(agent, "response.create")
        events = await until(agent, "response.done")
        assert IMAGE + "new" in str(engine.prompts[-1])
        assert (
            len([e for e in events if e["type"] == "conversation.item.done"]) == 2
        )  # the result and the answer
        if as_message:
            await send(agent, "conversation.item.delete", item_id="mine")
            assert (await until(agent, "conversation.item.deleted"))[-1]["item_id"] == "mine"
            await say(agent, "Look")
            await until(agent, "response.done")
            assert IMAGE + "new" not in str(engine.prompts[-1])


async def test_a_question_asked_again_comes_after_the_screen_as_it_is_now(store):
    engine = Talker([press("a")], ["Seen."])
    async with beside(engine, store) as here, connect(here.url) as agent:
        await start(agent)
        await send(agent, "input_image_buffer.append", image=IMAGE + "old")
        here.line.silent = True
        await say(agent, "Press a")
        await asyncio.sleep(0.3)
        here.line.cut()
        large = IMAGE + "new" + "A" * 3_000_000  # which takes a while to arrive
        await send(agent, "input_image_buffer.append", image=large)
        await asyncio.sleep(0.2)
        here.line.mend()
        await until(agent, "response.done")
    assert IMAGE + "new" in str(engine.prompts[1])[:10_000]


async def test_a_cancelled_answer_ends_also_without_a_line(store):
    async with beside(Talker(["Well", FOREVER], ["Yes."]), store) as here, connect(here.url) as agent:
        await start(agent)
        await say(agent, "Talk")
        await until(agent, "response.output_text.delta")
        here.line.cut()
        await asyncio.sleep(0.1)
        await send(agent, "response.cancel")
        done = (await until(agent, "response.done"))[-1]["response"]
        assert (done["status"], done["status_details"]["reason"]) == ("cancelled", "client_cancelled")
        await say(agent, "Still there?")
        here.line.mend()
        assert (await until(agent, "response.done"))[-1]["response"]["output"][0]["content"][0][
            "text"
        ] == "Yes."


class Counting(Talker):
    """Presses the button after the one that was pressed last."""

    def __init__(self, steps):
        super().__init__()
        self.steps = steps

    async def stream(self, messages, tools, *_, **__):
        done = max(
            (int(m["content"]) for m in messages if m["role"] == "tool" and m["content"].isdigit()), default=0
        )
        yield "Done." if done == self.steps else press(str(done + 1))


async def test_every_call_is_carried_out_once_however_often_the_line_breaks(store):
    steps = 40
    engine, done = Counting(steps), []
    chance = random.Random(5)
    async with beside(engine, store) as here, connect(here.url) as agent:
        await start(agent)

        async def break_it():
            while True:
                await asyncio.sleep(chance.uniform(0, 0.15))
                here.line.silent = chance.random() < 0.5
                await asyncio.sleep(chance.uniform(0, 0.03))
                here.line.cut()
                await asyncio.sleep(chance.uniform(0, 0.1))
                here.line.mend()

        breaking = asyncio.create_task(break_it())
        await say(agent, "Press them all")
        text = ""
        while not text:
            events = await until(agent, "response.done", within=30)  # it waits longer from try to try
            assert kinds(events).count("response.created") == 1
            response = events[-1]["response"]
            for item in response["output"]:
                if item["type"] == "function_call":
                    done.append(json.loads(item["arguments"])["button"])
                    await answer(agent, item, done[-1])
                else:
                    text = item["content"][0]["text"]
            await send(agent, "response.create")
        breaking.cancel()
    assert done == [str(n) for n in range(1, steps + 1)]


async def test_a_refusal_is_passed_on(store):
    async with serving(Talker(), store=store, door=OneKey(KEY)) as address:
        server = address.split("/v1")[0]
        async with relaying(server, 0) as relay:
            url = f"ws://127.0.0.1:{relay.sockets[0].getsockname()[1]}/v1/realtime?model=test"
            with pytest.raises(InvalidStatus) as refused:
                async with connect(url, additional_headers={"Authorization": "Bearer wrong"}):
                    pass
            assert refused.value.response.status_code == 401
            async with connect(url, additional_headers={"Authorization": f"Bearer {KEY}"}) as agent:
                assert (await receive(agent))["type"] == "session.created"
        async with relaying(server, 0, KEY) as relay:
            port = relay.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}/v1/realtime") as agent:
                assert (await receive(agent))["type"] == "session.created"
            with pytest.raises(InvalidStatus) as refused:
                async with connect(f"ws://127.0.0.1:{port}/v1/realtime", origin="https://elsewhere.example"):
                    pass
            assert refused.value.response.status_code == 403
            models = await asyncio.to_thread(lambda: json.load(urlopen(f"http://127.0.0.1:{port}/v1/models")))
            assert [model["id"] for model in models["data"]] == ["test"]


async def test_older_names_stay_older(store):
    older = {"OpenAI-Beta": "realtime=v1"}
    async with beside(Talker(["Hi."]), store) as here, connect(here.url, additional_headers=older) as agent:
        await start(agent)
        await say(agent, "Hello")
        events = kinds(await until(agent, "response.done"))
        assert "conversation.item.created" in events and "response.text.delta" in events
        assert "conversation.item.done" not in events


async def test_a_server_that_fails_every_time_is_given_up(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.relay.FIRST_PAUSE", 0.01)
    async with beside(Talker(), store) as here, connect(here.url) as agent:  # it has no answer at all
        await start(agent)
        await say(agent, "Hello")
        with pytest.raises(ConnectionClosed) as closed:
            await until(agent, "response.done")
    assert closed.value.rcvd.code == 1011


async def test_up_stands_beside_an_agent_when_it_is_given_a_live_server(store, monkeypatch, capsys):
    monkeypatch.setenv("OPENPERSIST_KEY", KEY)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    async with serving(Talker(), store=store, door=OneKey(KEY)) as address:
        a = SimpleNamespace(at=address.split("/v1")[0], port=port, model="", origin=[])
        running = asyncio.create_task(local.up(a))
        while "Ready at" not in capsys.readouterr().out:
            assert not running.done()
            await asyncio.sleep(0.05)
        async with connect(f"ws://127.0.0.1:{port}/v1/realtime") as agent:
            assert (await receive(agent))["type"] == "session.created"
        running.cancel()


async def test_what_makes_no_sense_is_answered_by_the_server(store):
    async with beside(Talker(), store) as here, connect(here.url) as agent:
        await start(agent)
        for event in (
            "no json",
            "[]",
            '{"type": "input_audio_buffer.append", "audio": 5}',
            '{"type": "nothing"}',
        ):
            await agent.send(event)
            assert (await receive(agent))["type"] == "error"
