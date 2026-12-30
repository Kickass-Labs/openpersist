"""Functions that run in the background: the session goes on, and the result is told once it is there."""

import asyncio
import json

import pytest
from service import IMAGE, answer, receive, send, serving, show
from test_conversation import PRESS, WAIT, Talker, press, sound, speak, the_call, type_text, until
from websockets.asyncio.client import connect

from openpersist.server.engine import EngineError

SLOW = PRESS | {"name": "slow", "background": True}
SPOKEN = sound(1) + sound(0.6, loud=False)
EARLY = {"type": "server_vad", "early_response_ms": 300}
QUIET = 0.3  # seconds, so that the tests don't take longer than they must


def slow(button="A"):
    return [{"name": "slow", "arguments": json.dumps({"button": button})}]


@pytest.fixture(autouse=True)
def soon(monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.QUIET", QUIET)


class Gate(Talker):
    """Holds back each answer from this one on, until it is let go."""

    def __init__(self, *answers, holds):
        super().__init__(*answers)
        self.holds, self.go = holds, asyncio.Event()

    async def stream(self, *args, **more):
        held = len(self.prompts) >= self.holds
        async for part in super().stream(*args, **more):
            if held:
                await self.go.wait()
            yield part


async def begin(socket, **more):
    created = await receive(socket)
    await send(socket, "session.update", session={"tools": [PRESS, SLOW], **more})
    assert (await receive(socket))["type"] == "session.updated"
    return created["session"]


async def start(socket):
    """Has the model start the slow function, and say so."""
    await type_text(socket, "Start it.")
    await send(socket, "response.create")
    call = the_call(await until(socket, "response.done"))
    await send(socket, "response.create")  # a client asks for the next answer without waiting
    await until(socket, "response.done")
    return call


async def goes_quiet(engine, prompts):
    """Nothing more is asked."""
    await asyncio.sleep(3 * QUIET)
    assert len(engine.prompts) == prompts


def told(prompt, what="has finished. Its result"):
    return json.dumps(prompt).count(what)


@pytest.mark.parametrize("says", ["nothing", "words", "words with a picture"])
async def test_a_picture_right_after_the_start_is_not_taken_for_something_new_to_do(store, says):
    engine = Talker([slow()], ["Started."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "one")
        await type_text(socket, "Start it.")
        await send(socket, "response.create")
        await until(socket, "response.done")
        await show(socket, "two")
        if says != "nothing":
            words = {"type": "input_text", "text": "What does this say?"}
            pictures = [{"type": "input_image", "image_url": IMAGE + "note"}] if "picture" in says else []
            item = {"type": "message", "role": "user", "content": [*pictures, words]}
            await send(socket, "conversation.item.create", item=item)
        await send(socket, "response.create")
        await until(socket, "response.done")
    assert told(engine.prompts[1], "The user has said nothing new") == (says == "nothing")


async def test_what_was_called_beside_it_is_gone_on_with(store):
    engine = Talker([slow() + press("A")], ["Pressed."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "Start it, and press A.")
        await send(socket, "response.create")
        calls = (await until(socket, "response.done"))[-1]["response"]["output"]
        await answer(socket, next(call for call in calls if call.get("name") == "press"))
        await show(socket, "one")
        await send(socket, "response.create")
        await until(socket, "response.done")
    assert not told(engine.prompts[1], "The user has said nothing new")


async def test_speech_is_answered_while_it_runs_and_the_result_is_told_by_itself(store):
    engine = Talker([slow()], ["Started."], ["Four."], ["It is done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        call = await start(socket)
        assert "running in the background" in engine.prompts[1][-1]["content"]
        await speak(socket, SPOKEN)
        await until(socket, "response.done")
        assert not told(engine.prompts[2])
        await answer(socket, call, "Saved as a.pdf")
        await until(socket, "response.done")
        assert told(engine.prompts[3]) == told(engine.prompts[3], "Saved as a.pdf") == 1
        await goes_quiet(engine, 4)


async def test_a_result_during_speech_is_told_after_the_answer_to_it(store):
    engine = Talker([slow()], ["Started."], ["Four."], ["It is done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        call = await start(socket)
        await speak(socket, sound(0.4))
        await answer(socket, call)
        for _ in range(8):
            await asyncio.sleep(QUIET / 4)
            await speak(socket, sound(0.1))
        assert len(engine.prompts) == 2
        await speak(socket, sound(0.6, loud=False))
        await until(socket, "response.done")
        await until(socket, "response.done")
        assert (told(engine.prompts[2]), told(engine.prompts[3])) == (0, 1)
        await goes_quiet(engine, 4)


async def test_a_result_during_another_call_is_told_after_that_is_answered(store):
    engine = Talker([slow()], ["Started."], [press("Export")], ["Exported."], ["It is done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        call = await start(socket)
        await type_text(socket, "Export it.")
        await send(socket, "response.create")
        other = the_call(await until(socket, "response.done"))
        await answer(socket, call)
        await goes_quiet(engine, 3)
        await answer(socket, other)
        await asyncio.sleep(QUIET / 3)  # a client takes a picture first
        await send(socket, "response.create")
        await until(socket, "response.done")
        await until(socket, "response.done")
        assert (told(engine.prompts[3]), told(engine.prompts[4])) == (0, 1)
        await goes_quiet(engine, 5)


async def test_a_result_during_an_answer_gets_one_of_its_own(store):
    engine = Gate([slow()], ["Started."], ["Four."], ["It is done."], holds=2)
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        call = await start(socket)
        await type_text(socket, "What is 2 + 2?")
        await send(socket, "response.create")
        await until(socket, "response.created")
        await answer(socket, call)
        await goes_quiet(engine, 3)
        engine.go.set()
        await until(socket, "response.done")
        await until(socket, "response.done")
        assert (told(engine.prompts[2]), told(engine.prompts[3])) == (0, 1)
        await goes_quiet(engine, 4)


async def test_a_result_while_the_model_watches_is_no_look_at_the_same_screen(store):
    engine = Talker([slow()], ["Started."], [WAIT], ["It is done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "one")
        call = await start(socket)
        await type_text(socket, "Tell me when the door opens.")
        await send(socket, "response.create")
        await until(socket, "response.done")
        await answer(socket, call)
        await until(socket, "response.done")
    last = engine.prompts[3][-1]["content"]
    assert told(last) == 1 and "Nothing" not in json.dumps(last) and last[-1]["text"].endswith("ok")


async def test_a_result_waits_for_the_end_of_speech_that_is_answered_early(store):
    engine = Talker([slow()], ["Started."], [press("Export")], *([WAIT] for _ in range(20)))
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket, audio={"input": {"turn_detection": EARLY}})
        call = await start(socket)
        await speak(socket, sound(0.2))
        await answer(socket, call)
        await speak(socket, sound(0.4))
        other = the_call(await until(socket, "response.done"))
        assert not told(engine.prompts[2])
        await answer(socket, other)
        engine.answers[:0] = [["Exported."], ["It is done."]]
        await speak(socket, sound(0.6, loud=False))
        await until(socket, "input_audio_buffer.speech_stopped")
        await until(socket, "response.done")
        await until(socket, "response.done")
        assert (told(engine.prompts[3]), told(engine.prompts[4])) == (0, 1)


async def test_a_result_is_told_although_the_sound_ends_in_the_middle_of_speech(store):
    engine = Talker([slow()], ["Started."], ["It is done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        call = await start(socket)
        await speak(socket, sound(0.4))  # and then someone switches the microphone off
        await answer(socket, call)
        await until(socket, "response.done")
        assert told(engine.prompts[2]) == 1


@pytest.mark.parametrize("when", ["while it runs", "before it is told", "while it is told", "after"])
async def test_a_break_neither_loses_nor_repeats_a_result(store, when):
    held = when == "while it is told"
    engine = Gate([slow()], ["Started."], ["It is done."], ["It is done."], holds=2 if held else 9)
    async with serving(engine, store=store, app="") as url:
        async with connect(url) as socket:
            session = await begin(socket)
            call = await start(socket)
            if when != "while it runs":
                await answer(socket, call)
                await until(socket, "conversation.item.done")
            if held:
                await until(socket, "response.created")
            if when == "after":
                await until(socket, "response.done")
        engine.go.set()
        async with connect(f"{url}&session={session['id']}") as socket:
            running = (await receive(socket))["session"].get("running_calls", [])
            assert [c["call_id"] for c in running] == [call["call_id"]] * (when == "while it runs")
            if running:
                await answer(socket, call)
            if when != "after":
                await until(socket, "response.done")
            await goes_quiet(engine, 4 if held else 3)
    assert told(engine.prompts[-1]) == 1


@pytest.mark.parametrize("order", ["slow first", "slow last", "the other is left"])
async def test_results_stand_in_the_order_of_their_calls(store, order):
    both = slow() + press("Export") if order == "slow first" else press("Export") + slow()
    engine = Talker([both], ["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "Do both.")
        await send(socket, "response.create")
        events = await until(socket, "response.done")
        calls = [e for e in events if e["type"] == "response.function_call_arguments.done"]
        if order == "the other is left":
            await type_text(socket, "Never mind.")
        else:
            await answer(socket, next(c for c in calls if c["name"] == "press"), "exported")
        await send(socket, "response.create")
        await until(socket, "response.done")
    asked = next(i for i, m in enumerate(engine.prompts[1]) if m.get("tool_calls"))
    results = engine.prompts[1][asked + 1 : asked + 3]
    assert [m.get("tool_call_id") for m in results] == [c["call_id"] for c in calls]


async def test_a_running_call_that_is_deleted_is_not_told(store):
    engine = Talker([slow()], ["Started."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "Start it.")
        await send(socket, "response.create")
        events = await until(socket, "response.done")
        await send(socket, "conversation.item.delete", item_id=the_call(events)["item_id"])
        await until(socket, "conversation.item.deleted")
        await answer(socket, the_call(events))
        assert (await until(socket, "error"))[-1]["error"]["type"] == "invalid_request_error"
        await goes_quiet(engine, 1)


async def test_a_result_during_an_answer_that_calls_something_waits_for_the_client_to_ask(store):
    engine = Gate([slow()], ["Started."], [press("Export")], ["Exported."], ["It is done."], holds=2)
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        call = await start(socket)
        await type_text(socket, "Export it.")
        await send(socket, "response.create")
        await until(socket, "response.created")
        await answer(socket, call)
        await asyncio.sleep(2 * QUIET)
        engine.go.set()
        await answer(socket, the_call(await until(socket, "response.done")))
        await asyncio.sleep(QUIET / 2)
        assert len(engine.prompts) == 3
        await send(socket, "response.create")
        await until(socket, "response.done")
        await until(socket, "response.done")
        assert (told(engine.prompts[3]), told(engine.prompts[4])) == (0, 1)
        await goes_quiet(engine, 5)


@pytest.mark.parametrize("says", [[], [EngineError("broken")]])
async def test_a_result_is_told_once_although_the_answer_before_it_failed(store, says):
    engine = Talker([slow()], ["Started."], says, says, ["Not asked for."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        call = await start(socket)
        await type_text(socket, "Thanks.")
        await send(socket, "response.create")
        await until(socket, "response.done")
        await answer(socket, call)
        await until(socket, "response.done")
        assert told(engine.prompts[3]) == 1
        await goes_quiet(engine, 4)


async def test_pictures_that_come_as_messages_do_not_hold_up_a_result(store):
    engine = Talker([slow()], ["Started."], ["It is done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        call = await start(socket)
        await answer(socket, call)
        for i in range(12):
            picture = {"type": "input_image", "image_url": f"data:image/jpeg;base64,{i}"}
            await send(
                socket,
                "conversation.item.create",
                item={"type": "message", "role": "user", "content": [picture]},
            )
            await asyncio.sleep(QUIET / 3)
        assert told(engine.prompts[2]) == 1


async def test_a_result_waits_while_someone_speaks_who_decides_when_to_send_it(store):
    engine = Talker([slow()], ["Started."], ["It is done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket, audio={"input": {"turn_detection": None}})
        call = await start(socket)
        await answer(socket, call)
        for _ in range(12):
            await speak(socket, sound(0.1))
            await asyncio.sleep(QUIET / 4)
        assert len(engine.prompts) == 2
        await until(socket, "response.done")
