"""Has the model read new pictures before anyone wants an answer: is what it read how the next prompt begins?"""

import asyncio
import json

import httpx
import pytest
from service import answer, serving, show
from test_conversation import (
    FOREVER,
    PRESS,
    Talker,
    begin,
    press,
    show_in_message,
    sound,
    speak,
    the_call,
    type_text,
    until,
)
from websockets.asyncio.client import connect

from openpersist.server.ahead import _begins
from openpersist.server.engine import VLLM, EngineError, LlamaCpp, Reply, Unavailable


class Reader(Talker):
    ahead = True

    def __init__(self, *answers, takes=0, error=None):
        super().__init__(*answers)
        self.starts, self.takes, self.error, self.finished, self.log = [], takes, error, 0, []
        self.known = []  # what was read last before each answer

    async def read_ahead(self, messages, tools, customer="", session=""):
        self.starts.append((json.loads(json.dumps(messages)), [tool["name"] for tool in tools]))
        self.log.append("read")
        await asyncio.sleep(self.takes)
        if self.error:
            raise self.error
        self.finished += 1
        self.log.append("has read")

    async def stream(self, *args, **options):
        self.log.append("asked")
        self.known.append(self.starts[-1] if self.starts else None)
        async for part in super().stream(*args, **options):
            yield part


async def have(count):
    async with asyncio.timeout(5):
        while not count():
            await asyncio.sleep(0.01)


def frames(messages):
    return [
        part["image_url"]["url"].partition(",")[2]
        for message in messages
        if isinstance(message["content"], list)
        for part in message["content"]
        if part["type"] == "image_url"
    ]


async def test_what_was_read_is_how_the_next_prompt_begins(store):
    engine = Reader([press("a")], ["Done."], [press("b")], ["Done."], ["Bye."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        for turn in ("one", "two"):
            await show(socket, turn)
            await have(lambda turn=turn: engine.starts and frames(engine.starts[-1][0])[-1:] == [turn])
            await type_text(socket, "Press it.")
            await socket.send('{"type": "response.create"}')
            call = the_call(await until(socket, "response.done"))
            assert _begins(engine.prompts[-1], engine.known[-1][0])
            assert engine.tools[-1] == engine.known[-1][1]
            await answer(socket, call)
            await show(socket, turn + " pressed")
            # Nobody has to say anything here, so the frame that it acted on stays.
            await have(lambda turn=turn: frames(engine.starts[-1][0])[-2:] == [turn, turn + " pressed"])
            await socket.send('{"type": "response.create"}')
            await until(socket, "response.done")
            assert _begins(engine.prompts[-1], engine.known[-1][0])
        # The user may say something new next, so older frames are gone from what is read after the answer.
        await have(lambda: frames(engine.starts[-1][0]) == ["two pressed"])
        await type_text(socket, "Thanks.")
        await socket.send('{"type": "response.create"}')
        await until(socket, "response.done")
        assert _begins(engine.prompts[-1], engine.known[-1][0])


async def test_a_model_that_only_reads_does_not_read_words_that_are_still_missing(store):
    class Ears(Talker):
        async def write_down(self, recordings, customer="", session=""):
            await asyncio.sleep(0.2)
            return Reply("Press it.")

    engine = Reader(["Yes."])
    engine.hears, engine.ears = False, Ears()
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "one")
        await speak(socket, sound(0.4, loud=False) + sound(1) + sound(0.6, loud=False))
        await until(socket, "response.done")
    assert all("written down" not in json.dumps(start) for start, _ in engine.starts)
    assert _begins(engine.prompts[0], engine.known[0][0])


async def test_an_answer_waits_for_its_own_picture_and_not_for_an_older_one(store):
    engine = Reader(["One."], ["Three."], takes=0.3)
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "one")
        await have(lambda: engine.starts)
        await type_text(socket, "What is this?")
        await socket.send('{"type": "response.create"}')
        await until(socket, "response.done")
        assert engine.log[:3] == ["read", "has read", "asked"]
        await have(lambda: engine.finished == 2)
        engine.log.clear()
        await show(socket, "two")
        await have(lambda: engine.log == ["read"])
        await show(socket, "three")
        await type_text(socket, "And this?")
        await socket.send('{"type": "response.create"}')
        await until(socket, "response.done")
        assert engine.log[:2] == ["read", "asked"]
        assert frames(engine.prompts[-1]) == ["three"]


async def test_of_many_frames_only_the_newest_is_read_next(store):
    engine = Reader(takes=0.5)  # longer than sending them all
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        for i in range(20):
            await show(socket, f"{i:04}")
        await have(lambda: engine.starts and frames(engine.starts[-1][0]) == ["0019"])
        await asyncio.sleep(0.2)
    assert len(engine.starts) <= 3  # fewer if they all came before the first was read
    assert frames(engine.starts[-1][0]) == ["0019"]


async def test_nothing_depends_on_it(store):
    engine = Reader(["Yes."], [FOREVER], error=Unavailable("away"))
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "one")
        await type_text(socket, "Is it on?")
        await socket.send('{"type": "response.create"}')
        assert (await until(socket, "response.done"))[-1]["response"]["status"] == "completed"
        await type_text(socket, "And now?")
        await socket.send('{"type": "response.create"}')
        await until(socket, "response.created")
        await have(lambda: engine.log[-1] == "asked")
        await socket.send('{"type": "response.cancel"}')
        assert (await until(socket, "response.done"))[-1]["response"]["status"] == "cancelled"
        reads = len(engine.starts)
        await show(socket, "two")
        await have(lambda: len(engine.starts) > reads)


async def test_it_is_off_unless_asked_for(store):
    engine = Reader(["Yes."])
    engine.ahead = False
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "one")
        await type_text(socket, "Is it on?")
        await socket.send('{"type": "response.create"}')
        await until(socket, "response.done")
    assert engine.starts == []


@pytest.mark.parametrize("kind, fewest", [(VLLM, 1), (LlamaCpp, 0)])
async def test_the_model_server_is_asked_for_no_answer(kind, fewest):
    sent = []

    def reply(request):
        if request.url.path == "/props":  # an older llama.cpp that says nothing about pictures
            return httpx.Response(200, json={})
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": ""}}]})

    engine = kind("https://a", "m")
    engine._http._transport, engine._http._mounts = httpx.MockTransport(reply), {}
    tool = {name: PRESS[name] for name in ("name", "description", "parameters")}
    await engine.read_ahead([{"role": "user", "content": "Hi"}], [tool])
    assert sent[0]["max_tokens"] == fewest
    assert "stream" not in sent[0]
    assert sent[0]["tools"][0]["function"]["name"] == "press"


@pytest.mark.parametrize(
    "last, ends", [("picture", "<|image|><__media_ours__>"), ("words", "<__media_ours__>\nIs it on?")]
)
async def test_llama_cpp_reads_no_further_than_the_messages_go(last, ends):
    sent = []

    def reply(request):
        if request.url.path == "/props":
            return httpx.Response(200, json={"media_marker": "<__media_ours__>"})
        body = json.loads(request.content)
        sent.append((request.url.path, body))
        words = "\nIs it on?" if last == "words" else ""
        prompt = f"<turn>user\n<|image|><__media_Xy12__>{words}<end>\n<turn>model\n"
        return httpx.Response(200, json={"prompt": prompt} if request.url.path == "/apply-template" else {})

    engine = LlamaCpp("http://127.0.0.1:1", "m")
    engine._http._transport, engine._http._mounts = httpx.MockTransport(reply), {}
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
    if last == "words":
        content.append({"type": "text", "text": "Is it on?"})
    await engine.read_ahead([{"role": "user", "content": content}], [])
    path, body = sent[-1]
    assert path == "/completion"
    assert body["prompt"] == {"prompt_string": body["prompt"]["prompt_string"], "multimodal_data": ["AAAA"]}
    assert body["prompt"]["prompt_string"].endswith(ends)
    assert body["n_predict"] == 0


async def test_typed_words_alone_are_not_worth_another_request(store):
    engine = Reader(["Yes."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "one")
        await have(lambda: engine.finished)
        await type_text(socket, "Is it on?")
        await until(socket, "conversation.item.done")
        await asyncio.sleep(0.1)
        assert len(engine.starts) == 1
        await socket.send('{"type": "response.create"}')
        await until(socket, "response.done")
        assert _begins(engine.prompts[0], engine.starts[0][0])


async def test_a_screen_that_blinks_by_itself_is_read_less_and_less(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.BY_ITSELF", 0)
    engine = Reader(["Done."], ["Yes."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await show_in_message(socket, "data:image/png;base64,0")
        await type_text(socket, "Write it.")
        await socket.send('{"type": "response.create"}')
        await until(socket, "response.done")
        engine.starts.clear()
        for n in range(1, 11):
            await show_in_message(socket, f"data:image/png;base64,{n}")
            await asyncio.sleep(0.05)
        assert 1 <= len(engine.starts) <= 2
        await type_text(socket, "Is it on?")
        await socket.send('{"type": "response.create"}')
        await until(socket, "response.done")
        assert "10" in frames(engine.prompts[-1])
        engine.starts.clear()
        await show_in_message(socket, "data:image/png;base64,new")  # after an answer it is read at once again
        async with asyncio.timeout(0.8):
            await have(lambda: engine.starts and "new" in frames(engine.starts[-1][0]))


async def test_nothing_is_read_ahead_for_an_answer_that_is_asked_for_at_once(store):
    """The answer would wait for another request that saves it nothing: 0.04 s with llama.cpp."""
    engine = Reader(["Yes."], ["No."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        for turn in (1, 2):
            engine.log.clear()
            await type_text(socket, f"Question {turn}?")
            await asyncio.sleep(0.002)  # about what lies between two messages of an app
            await socket.send('{"type": "response.create"}')
            await until(socket, "response.done")
            assert engine.log[0] == "asked"
            await asyncio.sleep(0.05)  # what follows the answer is read


async def test_a_llama_cpp_that_was_started_again_is_read_ahead_by_again():
    """It takes only its own marker, which is another one after each start."""
    marker, answers = "<__media_one__>", []

    def reply(request):
        if request.url.path == "/props":
            return httpx.Response(200, json={"media_marker": marker})
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "<__media_Xy12__><end>"})
        answers.append(400 if marker not in json.loads(request.content)["prompt"]["prompt_string"] else 200)
        return httpx.Response(answers[-1], json={})

    engine = LlamaCpp("http://127.0.0.1:1", "m")
    engine._http._transport, engine._http._mounts = httpx.MockTransport(reply), {}
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
    messages = [{"role": "user", "content": content}]
    await engine.read_ahead(messages, [])
    marker = "<__media_two__>"
    with pytest.raises(EngineError):
        await engine.read_ahead(messages, [])
    await engine.read_ahead(messages, [])
    assert answers == [200, 400, 200]
