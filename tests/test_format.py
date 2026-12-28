"""The parts of OpenAI's Realtime format that apps use to steer a session, beyond talking to it."""

import asyncio
import json

import pytest
from service import IMAGE, answer, receive, send, serving, show
from test_conversation import PRESS, Talker, begin, kinds, press, sound, speak, the_call, type_text, until
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from openpersist.server.engine import TooLong

OPEN = {**PRESS, "name": "open"}


async def picture(socket, id):
    content = [{"type": "input_image", "image_url": IMAGE + id}]
    item = {"id": id, "type": "message", "role": "user", "content": content}
    await send(socket, "conversation.item.create", item=item)
    await until(socket, "conversation.item.done")


async def delete(socket, id):
    await send(socket, "conversation.item.delete", item_id=id)
    assert (await until(socket, "conversation.item.deleted"))[-1]["item_id"] == id


async def ask(socket, **response):
    await send(socket, "response.create", response=response)
    return (await until(socket, "response.done"))[-1]["response"]


def seen(prompt):
    return json.dumps(prompt)


async def test_deleted_pictures_are_gone_from_the_prompt_also_after_a_restart(store):
    engine = Talker(["One."], ["Two."], ["Three."])
    async with serving(engine, store=store, app="") as url:
        async with connect(url) as socket:
            session = await begin(socket)
            await picture(socket, "a")
            await picture(socket, "b")
            await ask(socket)
            await delete(socket, "a")  # one that was answered
            await picture(socket, "c")
            await picture(socket, "d")
            await delete(socket, "c")  # and one that was not
            await type_text(socket, "What now?")
            await ask(socket)
            await delete(socket, "d")
            await type_text(socket, "And now?")
        assert [IMAGE + x in seen(engine.prompts[1]) for x in "abcd"] == [False, True, False, True]
        async with connect(f"{url}&session={session['id']}") as socket:
            await receive(socket)
            await ask(socket)
            await send(socket, "conversation.item.delete", item_id="a")
            assert "no item" in (await receive(socket))["error"]["message"]
    # Frames and pictures are not saved, so a line of words stands for each one that was not deleted.
    assert seen(engine.prompts[2]).count("The user sent a picture here") == 1
    assert [m["role"] for m in engine.prompts[2]] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]


async def test_deleting_while_an_answer_is_written_keeps_what_came_after_it(store):
    engine = Talker(["One."], ["Two."])
    go, started = asyncio.Event(), asyncio.Event()
    original = engine.stream

    async def stream(*args, **options):
        async for part in original(*args, **options):
            started.set()
            await go.wait()
            yield part

    engine.stream = stream
    async with serving(engine, store=store, app="") as url:
        async with connect(url) as socket:
            session = await begin(socket)
            await picture(socket, "a")
            await type_text(socket, "First.")
            await send(socket, "response.create")
            await started.wait()
            await send(socket, "conversation.item.delete", item_id="a")
            await type_text(socket, "Later.")
            await until(socket, "conversation.item.deleted")
            await until(socket, "conversation.item.done")
            go.set()
            await until(socket, "response.done")
        async with connect(f"{url}&session={session['id']}") as socket:
            await receive(socket)
            await ask(socket)
    texts = [
        m["content"] if isinstance(m["content"], str) else m["content"][-1]["text"] for m in engine.prompts[1]
    ]
    assert texts == ["Help.", "First.", "One.", "Later."]


async def test_a_deleted_call_takes_its_result_along(store):
    engine = Talker([press("Export")], ["Done."], [press("Save")], ["Hi."])
    async with serving(engine, store=store, app="") as url:
        async with connect(url) as socket:
            session = await begin(socket)
            await type_text(socket, "Export it")
            await send(socket, "response.create")
            events = await until(socket, "response.done")
            call, item = the_call(events), events[-1]["response"]["output"][0]
            await answer(socket, call, "it took 3 minutes")
            await ask(socket)
            await delete(socket, item["id"])
            [waiting] = (await ask(socket))["output"]
            await send(socket, "response.create")  # held up by the call, until that is deleted
            await delete(socket, waiting["id"])
            await until(socket, "response.done")
        assert "3 minutes" in seen(engine.prompts[1])
        assert "3 minutes" not in seen(engine.prompts[2]) and "tool_calls" not in seen(engine.prompts[3])
        async with connect(f"{url}&session={session['id']}") as socket:
            assert (await receive(socket))["session"]["unconfirmed_calls"] == []


async def test_a_deleted_result_leaves_the_call(store):
    engine = Talker([press("Export")], ["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "Export it")
        call = (await ask(socket))["output"][0]
        item = {"id": "r", "type": "function_call_output", "call_id": call["call_id"], "output": "a secret"}
        await send(socket, "conversation.item.create", item=item | {"id": call["id"]})
        assert "another item" in (await until(socket, "error"))[-1]["error"]["message"]
        await send(socket, "conversation.item.create", item=item)
        await delete(socket, "r")
        await ask(socket)
    assert engine.prompts[1][-1]["content"] == "(The app deleted this result.)"


async def test_items_can_be_looked_up_and_keep_their_ids(store):
    engine = Talker(["Hello.", press("Export")])
    async with serving(engine, store=store, app="") as url:
        async with connect(url) as socket:
            session = await begin(socket)
            await speak(socket, sound(0.4) + sound(0.6, loud=False))
            events = await until(socket, "response.done")
            ids = [e["item"]["id"] for e in events if e["type"] == "conversation.item.done"]
            before = [e["previous_item_id"] for e in events if e["type"] == "conversation.item.done"]
            assert len(ids) == 3 and before == [None, *ids[:2]]
        async with connect(f"{url}&session={session['id']}") as socket:
            await receive(socket)
            items = []
            for id in ids:
                await send(socket, "conversation.item.retrieve", item_id=id)
                items.append((await receive(socket))["item"])
    assert items[0]["content"] == [{"type": "input_audio", "transcript": "Words 1"}]
    assert items[1]["content"] == [{"type": "output_text", "text": "Hello."}]
    assert (items[2]["type"], items[2]["name"]) == ("function_call", "press")


async def test_asking_for_speech_keeps_everything_else(store):
    engine = Talker(["Hi."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await receive(socket)
        asked = {"instructions": "Help.", "tools": [PRESS], "output_modalities": ["audio"]}
        asked["audio"] = {"output": {"voice": "marin"}}
        await send(socket, "session.update", session=asked)
        session = (await receive(socket))["session"]
        assert session["output_modalities"] == ["text"] and session["tools"] == [PRESS]
        assert (await ask(socket, output_modalities=["audio"]))["output"][0]["content"][0]["text"] == "Hi."


async def test_what_is_not_supported_is_named_and_the_rest_applies(store):
    engine = Talker(["Hi."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await receive(socket)
        asked = {"instructions": "Help.", "tracing": "auto", "prompt": None}
        turns = {"type": "semantic_vad", "eagerness": "low", "create_response": False}
        asked["audio"] = {"input": {"turn_detection": turns, "noise_reduction": {"type": "near_field"}}}
        asked["audio"]["input"]["transcription"] = {"languages": ["de"], "keywords": ["Kiel"]}
        await send(socket, "session.update", session=asked)
        session = (await receive(socket))["session"]
        assert session["instructions"] == "Help."
        turns = session["audio"]["input"]["turn_detection"]
        assert (turns["type"], turns["create_response"]) == ("server_vad", False)
        turned = "audio.input.turn_detection"
        expected = {"tracing", "audio.input.noise_reduction", f"{turned}.type", f"{turned}.eagerness"}
        expected |= {f"audio.input.transcription.{name}" for name in ("languages", "keywords")}
        assert set(session["not_supported"]) == expected
        await send(socket, "session.update", session={"instrutions": "Help.", "voice": "marin"})
        assert (await receive(socket))["type"] == "session.updated"
        message = (await receive(socket))["error"]["message"]  # nobody knows this one, so it's a mistake
        assert "instrutions" in message and "voice" not in message
        await send(socket, "response.create", response={"reasoning": {"effort": "low"}, "colour": "red"})
        events = await until(socket, "response.done")
        message = next(e for e in events if e["type"] == "error")["error"]["message"]
        assert "colour" in message and "reasoning" not in message


async def test_settings_of_the_first_version_are_understood(store):
    engine = Talker([press("b")], ["Done."])
    nested = {"type": "function", "function": {k: v for k, v in PRESS.items() if k != "type"}}
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await receive(socket)
        asked = {"modalities": ["text"], "tools": [nested], "max_response_output_tokens": 50}
        asked |= {"input_audio_format": "pcm16", "turn_detection": None, "temperature": 0.8, "voice": "alloy"}
        await send(
            socket, "session.update", session=asked | {"input_audio_transcription": {"model": "whisper-1"}}
        )
        session = (await receive(socket))["session"]
        assert session["tools"] == [PRESS] and session["max_output_tokens"] == 50
        assert session["audio"]["input"]["turn_detection"] is None  # it says itself when someone is done
        assert session["not_supported"] == ["temperature"]
        await send(socket, "response.create", response={"modalities": ["text"]})
        events = await until(socket, "response.done")
        assert "error" not in [e["type"] for e in events]


async def test_a_client_of_the_first_version_gets_its_names(store):
    engine = Talker(["Hi."])
    headers = {"OpenAI-Beta": "realtime=v1"}
    async with (
        serving(engine, store=store, app="") as url,
        connect(url, additional_headers=headers) as socket,
    ):
        assert (await receive(socket))["session"]["modalities"] == ["text"]
        await send(socket, "response.create")
        types = [e["type"] for e in await until(socket, "response.done")]
        assert "response.text.delta" in types and "conversation.item.created" in types
        assert not {"response.output_text.delta", "conversation.item.added", "conversation.item.done"} & {
            *types
        }


async def test_a_picture_may_come_without_its_kind(store):
    engine = Talker(["A picture."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await send(socket, "input_image_buffer.append", image="/9j/4AAQ")
        await ask(socket)
    parts = [part for m in engine.prompts[-1] if isinstance(m["content"], list) for part in m["content"]]
    assert "data:image/jpeg;base64,/9j/4AAQ" in [
        p["image_url"]["url"] for p in parts if p["type"] == "image_url"
    ]


async def test_the_name_of_an_openai_model_means_the_first_one_here(store):
    async with serving(Talker(["Hi."]), store=store, app="") as url:
        for name in ("gpt-realtime", "gpt-realtime-2.1", "gpt-4o-realtime-preview", "gpt-audio-1.5"):
            async with connect(url.replace("model=test", f"model={name}")) as socket:
                assert (await receive(socket))["session"]["model"] == "test"
        with pytest.raises(InvalidStatus):
            await connect(url.replace("model=test", "model=gpt-5"))


async def test_a_call_is_an_item_before_it_is_to_be_carried_out(store):
    async with (
        serving(Talker([press("b")]), store=store, app="") as url,
        connect(url) as socket,
    ):
        await begin(socket, tools=[PRESS])
        await send(socket, "response.create")
        events = await until(socket, "response.done")
        types = [e["type"] for e in events if e.get("item", {}).get("type") != "message"]
        assert types.index("conversation.item.added") < types.index("response.function_call_arguments.done")


async def test_the_app_can_say_which_tools_to_use_and_how_much_to_write(store):
    engine = Talker(*[["Hi."]] * 6)
    async with serving(engine, store=store, app="") as url:
        async with connect(url) as socket:
            session = await begin(socket, tools=[PRESS, OPEN], tool_choice="required", max_output_tokens=100)
            await show(socket, "one")
            await ask(socket)
            await ask(socket, tool_choice={"type": "function", "name": "open"}, max_output_tokens="inf")
            await ask(socket, tool_choice="none")
            await ask(socket, tools=[OPEN], tool_choice="auto")
            done = await ask(socket, metadata={"for": "me"})
            assert done["metadata"] == {"for": "me"} and done["max_output_tokens"] == 100
        async with connect(f"{url}&session={session['id']}") as socket:
            again = (await receive(socket))["session"]
            assert (again["tool_choice"], again["max_output_tokens"]) == ("required", 100)
    assert engine.tools[:5] == [["press", "open"], ["open"], [], ["open", "keep_watching"], ["press", "open"]]
    assert engine.asked[:5] == [(True, 100), (True, None), (False, 100), (False, 100), (True, 100)]


async def test_an_answer_that_is_cut_short_says_so(store):
    engine = Talker(["Once upon", TooLong("the answer was too long")], [" a time."], ["The end."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "Tell me a story")
        done = await ask(socket, max_output_tokens=2)
        assert (done["status"], done["status_details"]["reason"]) == ("incomplete", "max_output_tokens")
        assert done["output"][0]["status"] == "incomplete"
        await ask(socket)
        await ask(socket)
    assert engine.prompts[1][-1] == {"role": "assistant", "content": "Once upon"}
    # The model servers refuse a prompt that ends with two answers.
    assert [m["role"] for m in engine.prompts[2][-3:]] == ["assistant", "assistant", "user"]


async def test_an_earlier_conversation_can_be_loaded(store):
    engine = Talker(["Tea again?"], ["Yes."])
    async with serving(engine, store=store, app="") as url:
        async with connect(url) as socket:
            session = await begin(socket)
            for role, kind, text in (
                ("system", "input_text", "The user is called Sam."),
                ("user", "input_text", "I like tea."),
                ("assistant", "output_text", "Noted."),
                ("user", "input_text", "What do I like?"),
            ):
                item = {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}
                await send(socket, "conversation.item.create", item=item)
                assert (await until(socket, "conversation.item.done"))[-1]["item"]["role"] == role
            await ask(socket)
        async with connect(f"{url}&session={session['id']}") as socket:
            await receive(socket)
            await ask(socket)
    first, again = engine.prompts
    assert [m["role"] for m in first] == ["system", "user", "assistant", "user"]
    assert "Sam" in seen(first[1]) and "I like tea" in seen(first[1]) and first[2]["content"] == "Noted."
    assert again[:-1] == [*first, {"role": "assistant", "content": "Tea again?"}]
    assert again[-1]["role"] == "user"


async def test_a_place_in_the_conversation_that_we_cannot_give_is_named(store):
    async with serving(Talker(), store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        content = [{"type": "input_text", "text": "Hi"}]
        for id, after, named in (("a", "root", False), ("b", "a", False), ("c", "a", True)):
            item = {"id": id, "type": "message", "role": "user", "content": content}
            await send(socket, "conversation.item.create", item=item, previous_item_id=after)
            await until(socket, "conversation.item.done")
            if named:
                assert "previous_item_id" in (await receive(socket))["error"]["message"]


async def test_a_model_that_calls_what_it_was_not_given_fails(store):
    engine = Talker([press("Export")], [press("Export")])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        assert (await ask(socket, tool_choice="none"))["status"] == "failed"


async def test_a_long_recording_that_was_written_down_keeps_its_place(store):
    """Two recordings of one item become one text, and what was said after it must not move."""
    engine = Talker(["One."], ["Two."])
    async with serving(engine, store=store, app="") as url:
        async with connect(url) as socket:
            session = await begin(socket, audio={"input": {"turn_detection": None}})
            for _ in range(4):
                await speak(socket, sound(10))
            await send(socket, "input_audio_buffer.commit")
            await ask(socket)
            await type_text(socket, "Later.")
            await until(socket, "conversation.item.done")
        async with connect(f"{url}&session={session['id']}") as socket:
            await receive(socket)
            await ask(socket)
    assert kinds(engine.prompts[0][-1]).count("input_audio") == 2
    assert [m["role"] for m in engine.prompts[1]] == ["system", "user", "assistant", "user"]
    assert "Later." in seen(engine.prompts[1][-1])
