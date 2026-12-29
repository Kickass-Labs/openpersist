"""The mode in which the model is asked while someone is still speaking."""

import asyncio
import base64
import io
import json
import wave

import pytest
from service import answer, receive, send, serving, show
from test_conversation import (
    FOREVER,
    PRESS,
    WAIT,
    Scribe,
    Talker,
    deaf,
    kinds,
    press,
    sound,
    the_call,
    type_text,
    until,
    written,
)
from websockets.asyncio.client import connect

import openpersist
from openpersist.server.engine import Piece, Unavailable

QUIET = sound(0.6, loud=False)
SPEECH = "input_audio_buffer.speech_started"


def listening(**more):
    return {"input": {"turn_detection": {"type": "server_vad", "early_response_ms": 300, **more}}}


async def begin(socket, tools=(PRESS,), **more):
    created = await receive(socket)
    await send(socket, "session.update", session={"tools": list(tools), "audio": listening(**more)})
    assert (await receive(socket))["type"] == "session.updated"
    return created["session"]["id"]


async def speak(socket, pcm):
    """In one piece, so that how fast the pieces arrive does not decide how often the model is asked."""
    await send(socket, "input_audio_buffer.append", audio=base64.b64encode(pcm).decode())


async def asked(engine, times):
    async with asyncio.timeout(5):
        while len(engine.prompts) < times:
            await asyncio.sleep(0.01)


def seconds(part):
    with wave.open(io.BytesIO(base64.b64decode(part["input_audio"]["data"]))) as file:
        return file.getnframes() / file.getframerate()


def sounds(prompt):
    return [p for m in prompt if m["role"] == "user" for p in m["content"] if p["type"] == "input_audio"]


async def test_a_call_comes_while_someone_is_still_speaking_and_the_rest_is_answered_after(store):
    engine = Talker([WAIT], [press("Export")], [WAIT], ["Exported, and saved."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "one")
        await speak(socket, sound(0.6))
        await asked(engine, 1)
        await speak(socket, sound(0.4))
        events = await until(socket, "response.done")
        types = [e["type"] for e in events]
        # The first ask found nothing to do, and the client hears nothing of it.
        assert types.count("response.created") == 1
        assert "input_audio_buffer.speech_stopped" not in types
        added = next(e["item"] for e in events if e["type"] == "conversation.item.added")
        assert (added["id"], added["status"]) == (
            next(e["item_id"] for e in events if e["type"] == SPEECH),
            "in_progress",
        )

        await answer(socket, the_call(events), "pressed")
        await show(socket, "two")
        await send(socket, "response.create")
        await asked(engine, 3)
        await speak(socket, sound(0.2) + QUIET)
        events = await until(socket, "response.done")
        assert events[-1]["response"]["output"][0]["content"][0]["text"] == "Exported, and saved."
        done = [e["item"] for e in events if e["type"] == "conversation.item.done"]
        assert [i["id"] for i in done].count(added["id"]) == 1
        assert next(i for i in done if i["id"] == added["id"])["status"] == "completed"

    first, second, third, last = engine.prompts
    assert "still speaking" in first[-1]["content"][-1]["text"]
    assert kinds(first[-1]) == ["image_url", "input_audio", "text", "text"]
    assert seconds(sounds(first)[0]) < seconds(sounds(second)[0])
    # What was said stays one recording, which goes on where it began: before the call.
    assert [m["role"] for m in last] == ["user", "assistant", "tool", "user"]
    assert len(sounds(third)) == len(sounds(last)) == 1
    assert seconds(sounds(last)[0]) > 1.5
    assert kinds(last[0]) == ["image_url", "input_audio", "text"]  # with the words
    assert "finished speaking" in last[-1]["content"][-1]["text"]
    assert (
        len({tuple(tools) for tools in engine.tools}) == 1
    )  # or the model server would read all of it again


async def test_it_is_off_unless_the_client_asks_for_it(store):
    engine = Talker(["Hi."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        created = await receive(socket)
        assert "early_response_ms" not in created["session"]["audio"]["input"]["turn_detection"]
        await send(socket, "session.update", session={"tools": [PRESS]})
        await speak(socket, sound(2) + QUIET)
        await until(socket, "response.done")
    assert len(engine.prompts) == 1 and engine.tools == [["press"]]


async def test_words_stay_here_until_the_speech_is_over(store):
    engine = Talker(["Sure, ", "I will."], ["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(0.4))
        await asked(engine, 1)
        await speak(socket, QUIET)
        events = await until(socket, "response.done")
        assert [e["text"] for e in events if e["type"] == "response.output_text.done"] == ["Done."]
    assert "Sure" not in json.dumps(engine.prompts[1])


async def test_an_early_look_does_not_hold_up_the_answer(store):
    engine = Talker([FOREVER], ["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(0.4))
        await asked(engine, 1)
        await speak(socket, QUIET)
        events = await until(socket, "response.done")
        assert events[-1]["response"]["status"] == "completed"


async def test_a_call_that_has_begun_is_finished_when_the_speech_ends(store):
    go = asyncio.Event()

    class Slow(Talker):
        async def stream(self, *args, **options):
            async for part in super().stream(*args, **options):
                yield part
                if len(self.prompts) == 1 and not isinstance(part, list):
                    await go.wait()

    engine = Slow([*written("press", '{"button": ', '"A"}')], ["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(0.4))
        await until(socket, "response.function_call_arguments.delta")
        await speak(socket, QUIET)
        await until(socket, "input_audio_buffer.committed")
        go.set()
        call = the_call(await until(socket, "response.done"))
        await answer(socket, call, "pressed")
        await until(socket, "response.done")
    assert [m["role"] for m in engine.prompts[1]] == ["user", "assistant", "tool", "user"]


async def test_without_transcripts_it_goes_by_the_sound(store):
    engine = Talker([press("A")])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await receive(socket)
        audio = {"input": listening()["input"] | {"transcription": None}}
        await send(socket, "session.update", session={"tools": [PRESS], "audio": audio})
        await speak(socket, sound(0.4))
        await until(socket, "response.done")
    assert kinds(engine.prompts[0][0]) == ["input_audio", "text"] and not engine.recordings


async def test_a_model_that_does_not_hear_is_asked_once_there_are_new_words(store):
    ears = Scribe("Press", "Press", "Press A", "Press A and then rest.")
    engine = deaf([WAIT], [press("A")], ["Done."], ears=ears)
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(0.4))
        await asked(engine, 1)
        await speak(socket, sound(0.4))
        while len(ears.answers) > 2:  # the same words again: nothing to ask
            await asyncio.sleep(0.01)
        assert len(engine.prompts) == 1
        await speak(socket, sound(0.4))
        call = the_call(await until(socket, "response.done"))
        await answer(socket, call, "pressed")
        await speak(socket, QUIET)
        await until(socket, "response.done")
    assert engine.prompts[1][0]["content"][0]["text"] == "Press A"
    assert engine.prompts[2][0]["content"][0]["text"] == "Press A and then rest."


async def test_a_break_in_the_middle_keeps_what_was_done(store):
    engine = Talker([press("A")], ["Go on."])
    async with serving(engine, store=store, app="") as url:
        async with connect(url) as socket:
            session = await begin(socket)
            await speak(socket, sound(0.4))
            call = the_call(await until(socket, "response.done"))
        async with connect(f"{url}&session={session}") as socket:
            created = (await receive(socket))["session"]
            assert created["audio"]["input"]["turn_detection"]["early_response_ms"] == 300
            assert [c["call_id"] for c in created["unconfirmed_calls"]] == [call["call_id"]]
            await answer(socket, call, "pressed")
            await send(socket, "response.create")
            await until(socket, "response.done")
    assert [m["role"] for m in engine.prompts[1]] == ["user", "assistant", "tool"]
    assert engine.prompts[1][0]["content"][0]["text"] == "Words 1"  # what it acted on


async def test_a_typed_question_is_answered_while_someone_speaks(store):
    engine = Talker([WAIT], ["Four."], ["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(0.4))
        await asked(engine, 1)
        await type_text(socket, "What is 2 + 2?")
        await send(socket, "response.create")
        events = await until(socket, "response.done")
        assert events[-1]["response"]["output"][0]["content"][0]["text"] == "Four."
        await speak(socket, QUIET)
        await until(socket, "response.done")
    assert not sounds(engine.prompts[1])
    assert [m["role"] for m in engine.prompts[2]] == ["user", "assistant", "user"]
    assert len(sounds(engine.prompts[2])) == 1


async def test_sound_that_is_cleared_is_forgotten(store):
    engine = Talker([WAIT], ["Hm?"])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(0.4))
        await asked(engine, 1)
        await send(socket, "input_audio_buffer.clear")
        events = await until(socket, "input_audio_buffer.cleared")
        assert events[-2]["type"] == "conversation.item.deleted"
        await speak(socket, QUIET)
        await type_text(socket, "Hello")
        await send(socket, "response.create")
        await until(socket, "response.done")
    assert not sounds(engine.prompts[1])


async def test_a_failure_while_someone_speaks_is_made_good_after(store):
    engine = Talker([Unavailable("away")], ["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(0.4))
        await asked(engine, 1)
        await speak(socket, QUIET)
        events = await until(socket, "response.done")
        assert events[-1]["response"]["status"] == "completed"
        assert not [e for e in events if e["type"] == "error"]


async def test_a_wrong_call_is_taken_back(store):
    engine = Talker([*written("press", '{"knob": 1}')], ["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(0.4))
        events = await until(socket, "response.done")
        assert events[-1]["response"]["status"] == "cancelled"
        assert "response.function_call_arguments.done" not in [e["type"] for e in events]
        await speak(socket, QUIET)
        await until(socket, "response.done")
    assert "knob" not in json.dumps(engine.prompts[1])


async def test_cancel_stops_a_look_that_the_client_does_not_know_of(store):
    engine = Talker([FOREVER, press("A")], ["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(0.4))
        await asked(engine, 1)
        await send(socket, "response.cancel")
        assert (await until(socket, "error"))[-1]["error"]["code"] == "response_cancel_not_active"
        await speak(socket, QUIET)
        await until(socket, "response.done")


async def test_long_speech_is_several_recordings_in_their_order(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.audio.MAX_SECONDS", 1)
    engine = Talker([press("A")], ["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(0.4))
        await answer(socket, the_call(await until(socket, "response.done")))
        engine.answers = [[WAIT] for _ in range(20)] + [["Done."]]
        for _ in range(8):
            await speak(socket, sound(0.3))
            await asyncio.sleep(0.02)
        engine.answers = [["Done."]]
        await speak(socket, QUIET)
        await until(socket, "response.done")
    last = engine.prompts[-1]
    assert [round(seconds(s), 1) for s in sounds(last)][:-1] == [1.0] * (len(sounds(last)) - 1)
    assert kinds(last[0])[:3] == ["input_audio"] * 3 and sounds(last[1:]) == []


@pytest.mark.parametrize(
    "wrong", [{"early_response_ms": 50}, {"early_response_ms": True}, {"create_response": False}]
)
async def test_wrong_settings_are_refused(store, wrong):
    async with serving(Talker(), store=store, app="") as url, connect(url) as socket:
        await receive(socket)
        await send(socket, "session.update", session={"audio": listening(**wrong)})
        assert "early_response_ms" in (await receive(socket))["error"]["message"]


async def test_the_python_client_acts_early(store):
    pressed = asyncio.Event()

    def press_it(button: str) -> str:
        """Press a button"""
        pressed.set()
        return "ok"

    call = [{"name": "press_it", "arguments": '{"button": "A"}'}]
    engine = Talker([call], *([WAIT] for _ in range(50)))
    async with (
        serving(engine, store=store, app="") as url,
        openpersist.connect("test", server=url.split("/v1/")[0], tools=[press_it], early=0.3) as live,
    ):
        await live.hear(sound(0.6))
        await asyncio.wait_for(pressed.wait(), 5)  # and nobody has stopped speaking


async def test_a_call_goes_out_mid_sentence_while_the_model_still_writes(store):
    call = Piece(0, "press", '{"button": "Export"}')
    engine = Talker([call, FOREVER], ["Exported."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(0.6))
        call = the_call(await until(socket, "response.function_call_arguments.done"))
        await answer(socket, call, "pressed")
        await send(socket, "response.cancel")
        events = await until(socket, "response.done")
        assert [i["type"] for i in events[-1]["response"]["output"]] == ["function_call"]
        await speak(socket, sound(0.2) + QUIET)
        events = await until(socket, "response.done")
    last = engine.prompts[-1]
    assert [m["role"] for m in last] == ["system", "user", "assistant", "tool", "user"][-len(last) :]
    assert len(sounds(last)) == 1
    assert "finished speaking" in last[-1]["content"][-1]["text"]
