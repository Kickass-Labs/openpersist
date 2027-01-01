"""With `duplex`, what someone says or types joins the answer that is being given, and nothing stops for it."""

import asyncio
import json

import pytest
from service import answer, receive, send, serving, show
from test_conversation import (
    FOREVER,
    PRESS,
    WAIT,
    Talker,
    press,
    sound,
    the_call,
    type_text,
    until,
)
from test_conversation import speak_at_once as speak
from websockets.asyncio.client import connect

import openpersist

SPOKEN = sound(0.6) + sound(0.6, loud=False)


def said(prompt):
    return json.dumps(prompt)


def place(url):
    return url.split("/v1/")[0]


async def begin(socket, tools=()):
    created = await receive(socket)
    await send(socket, "session.update", session={"duplex": True, "tools": list(tools)})
    updated = await receive(socket)
    assert updated["session"]["duplex"] is True
    return created["session"]["id"]


async def ask(socket, text):
    await type_text(socket, text)
    await send(socket, "response.create")


@pytest.mark.parametrize("how", ["typed", "spoken"])
async def test_what_is_said_joins_the_answer_that_is_being_written(store, how):
    engine = Talker(["It is on Tuesday.", FOREVER], [" Or rather on Wednesday."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await ask(socket, "When is it?")
        await until(socket, "response.output_text.delta")
        await show(socket, "two")
        if how == "typed":
            await ask(socket, "Make it Wednesday")
        else:
            await speak(socket, SPOKEN)
        events = await until(socket, "response.done")
    types = [e["type"] for e in events]
    assert "response.created" not in types  # it is still the same answer
    joined = next(e for e in events if e["type"] == "response.joined")
    done = events[-1]["response"]
    assert joined["response_id"] == done["id"] and joined["output_from"] == 1 and len(joined["item_ids"]) == 1
    assert done["status"] == "completed"
    assert [o["content"][0]["text"] for o in done["output"]] == [
        "It is on Tuesday.",
        " Or rather on Wednesday.",
    ]
    assert [o["status"] for o in done["output"]] == ["incomplete", "completed"]
    first, then = engine.prompts
    assert then[: len(first)] == first  # so that the model server only reads what is new
    assert [m["role"] for m in then] == ["user", "assistant", "user"]
    assert then[1]["content"] == "It is on Tuesday."
    assert "two" in said(then[2]) and "while you were giving" in said(then[2])


async def test_speaking_alone_stops_nothing(store):
    engine = Talker(["One, ", "two."], ["Hm."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(0.4))
        await until(socket, "input_audio_buffer.speech_started")
        await ask(socket, "Count")
        events = await until(socket, "response.done")
        assert events[-1]["response"]["status"] == "completed"
        assert events[-1]["response"]["output"][0]["content"][0]["text"] == "One, two."


async def test_a_call_that_is_not_complete_is_written_anew_with_what_was_said(store):
    from openpersist.server.engine import Piece

    engine = Talker([Piece(0, "press", '{"button": "Ex'), FOREVER], [press("Save")])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, [PRESS])
        await ask(socket, "Press Export")
        await until(socket, "response.function_call_arguments.delta")
        await ask(socket, "No, Save")
        events = await until(socket, "response.done")
        assert the_call(events)["arguments"] == '{"button": "Save"}'
        broken = next(e["item"] for e in events if e["type"] == "response.output_item.done")
        assert broken["status"] == "incomplete"
    assert "Ex" not in said(engine.prompts[1]).replace("Export", "")
    assert "while you were giving" not in said(engine.prompts[1])  # nothing of it is left


async def test_a_question_is_answered_while_a_function_runs(store):
    engine = Talker([press("Export")], ["It is three."], ["Exported."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        id = await begin(socket, [PRESS])
        await ask(socket, "Export it")
        events = await until(socket, "response.done")
        await speak(socket, SPOKEN)
        words = await until(socket, "response.done")
        assert words[-1]["response"]["output"][0]["content"][0]["text"] == "It is three."
        await answer(socket, the_call(events), "saved to a.csv")
        await send(socket, "response.create")
        last = await until(socket, "response.done")
        assert last[-1]["response"]["output"][0]["content"][0]["text"] == "Exported."
    second, third = engine.prompts[1:]
    assert "still running" in second[2]["content"]
    assert third[: len(second)][2]["content"] == second[2]["content"]
    assert "press has ended" in said(third[-1]) and "saved to a.csv" in said(third[-1])

    again = Talker(["Yes."])  # also after a restart of the service
    async with serving(again, store=store) as url, connect(f"{url}&session={id}") as socket:
        await receive(socket)
        await ask(socket, "Done?")
        await until(socket, "response.done")
    assert "still running" in said(again.prompts[0]) and "saved to a.csv" in said(again.prompts[0])


async def test_a_result_that_comes_before_the_answer_stands_in_front_of_the_words(store):
    """Behind them, models went on with a call that had failed, and passed over what they were asked for."""
    engine = Talker([press("Export")], [FOREVER], ["Receipts it is."], ["Yes."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        id = await begin(socket, [PRESS])
        await ask(socket, "Export it")
        events = await until(socket, "response.done")
        await ask(socket, "Do the receipts instead")
        async with asyncio.timeout(5):
            while len(engine.prompts) < 2:
                await asyncio.sleep(0.01)
        await answer(socket, the_call(events), "not allowed")
        await send(socket, "response.create")
        done = await until(socket, "response.done")
        assert done[-1]["response"]["output"][0]["content"][0]["text"] == "Receipts it is."
    assert "still running" in engine.prompts[1][2]["content"]
    assert engine.prompts[2][2]["content"] == "not allowed"
    assert said(engine.prompts[2]).count("not allowed") == 1 and "still running" not in said(
        engine.prompts[2]
    )
    assert "Do the receipts instead" in said(engine.prompts[2][-1])

    again = Talker(["Yes."])  # also after a restart of the service
    async with serving(again, store=store) as url, connect(f"{url}&session={id}") as socket:
        await receive(socket)
        await ask(socket, "Done?")
        await until(socket, "response.done")
    assert again.prompts[0][2]["content"] == "not allowed"


async def test_a_quick_function_is_waited_for(store):
    engine = Talker([press("Export")], ["Exported, and it is three."], [WAIT])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, [PRESS])
        await ask(socket, "Export it")
        events = await until(socket, "response.done")
        await ask(socket, "What time is it?")
        await asyncio.sleep(0.1)
        await answer(socket, the_call(events), "saved")
        await send(socket, "response.create")
        await until(socket, "response.done")
    assert "saved" in said(engine.prompts[1]) and "still running" not in said(engine.prompts[1])


async def test_the_python_client_goes_on_and_answers(store):
    finish, begun = asyncio.Event(), []

    async def press(name: str):
        """Presses it"""
        begun.append(name)
        await finish.wait()
        return "ok"

    def calls(*names):
        return [[{"name": "press", "arguments": json.dumps({"name": name})} for name in names]]

    engine = Talker(calls("one", "two"), ["It is three."], ["All done."])
    async with (
        serving(engine, store=store) as url,
        openpersist.connect("test", server=place(url), tools=[press], duplex=True) as live,
    ):
        work = asyncio.create_task(live.ask("Press them"))
        while not begun:
            await asyncio.sleep(0.01)
        assert await live.ask("What time is it?") == "It is three."
        finish.set()
        async with asyncio.timeout(5):
            while len(engine.prompts) < 3:
                await asyncio.sleep(0.01)
        await work
    assert begun == ["one"]  # the second had not begun, and is decided anew with what was said
    assert "not carried out: the user spoke up first" in said(engine.prompts[2])


async def test_an_ask_gets_only_what_was_written_after_it(store):
    engine = Talker(["Once upon a time", FOREVER], ["It is three."])
    async with (
        serving(engine, store=store) as url,
        openpersist.connect("test", server=place(url), duplex=True) as live,
    ):
        story = asyncio.create_task(live.ask("Tell me a story"))
        async for event in live:
            if event["type"] == "response.output_text.delta":
                break
        assert await live.ask("What time is it?") == "It is three."
        assert await story == "Once upon a timeIt is three."


async def test_after_a_question_between_two_calls_the_work_goes_on(store):
    pressed = []

    async def press(name: str):
        """Presses it"""
        pressed.append(name)
        await asyncio.sleep(0.05)
        return "ok"

    def calls(name):
        return [[{"name": "press", "arguments": json.dumps({"name": name})}]]

    wait = [[{"name": "keep_watching", "arguments": "{}"}]]
    engine = Talker(
        calls("one"),
        ["It is three."],
        calls("two"),
        ["Two is pressed."],
        calls("three"),
        ["All pressed."],
        wait,
        ["You are welcome."],
        wait,
    )
    async with (
        serving(engine, store=store) as url,
        openpersist.connect("test", server=place(url), tools=[press], duplex=True) as live,
    ):
        work = asyncio.create_task(live.ask("Press all three"))
        while not pressed:
            await asyncio.sleep(0.01)
        assert await live.ask("What time is it?") == "It is three."
        async with asyncio.timeout(5):
            while len(engine.prompts) < 7:
                await asyncio.sleep(0.01)
        await work
        assert pressed == ["one", "two", "three"]
        assert "still working" in said(engine.prompts[1][-1])
        for i in (2, 4, 6):  # also when it stops once more on the way
            assert "said nothing since" in said(engine.prompts[i][-1]) and "keep_watching" in engine.tools[i]
            assert "finished" not in said(engine.prompts[i][-1])  # the server doesn't know that
        assert await live.ask("Thanks") == "You are welcome."  # nothing was going on, so nothing goes on
        await asyncio.sleep(0.2)
    assert len(engine.prompts) == 8


async def test_after_a_question_in_the_middle_of_a_word_about_the_work_it_goes_on(store):
    engine = Talker([press("one")], ["One is pressed.", FOREVER], ["It is three."], [press("two")])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, [PRESS])
        await ask(socket, "Press both")
        await answer(socket, the_call(await until(socket, "response.done")), "ok")
        await send(socket, "response.create")
        await until(socket, "response.output_text.delta")
        await ask(socket, "What time is it?")
        await until(socket, "response.done")
        assert json.loads(the_call(await until(socket, "response.done"))["arguments"]) == {"button": "two"}
    assert "while you were giving" in said(engine.prompts[2][-1])
    assert "said nothing since" in said(engine.prompts[3][-1])


class Quick(Talker):
    """Writes the space with the word behind it, as models do, and four sentences a second."""

    async def stream(self, messages, *rest, **more):
        async for part in super().stream(messages, *rest, **more):
            if part == " It":
                await asyncio.sleep(0.25)
            yield part


async def test_it_stops_at_the_end_of_the_sentence_and_not_when_all_is_written(store):
    sentence = [" It", " costs", " 3", ".", "5", " euros", "."]
    engine = Quick(sentence * 40, [" And in Lisbon 2."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await ask(socket, "What does it cost?")
        await until(socket, "response.output_text.delta")
        await ask(socket, "And in Lisbon?")
        events = await until(socket, "response.done")
    first, then = (o["content"][0]["text"] for o in events[-1]["response"]["output"])
    whole = " It costs 3.5 euros."
    assert first == whole * (len(first) // len(whole)) and len(first) < 4 * len(whole)
    assert then == " And in Lisbon 2."
