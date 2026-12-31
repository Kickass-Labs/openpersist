import asyncio
import base64
import io
import json
import math
import time
import wave
from array import array
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageDraw
from service import IMAGE, answer, look, receive, send, serving, show
from websockets.asyncio.client import connect

import openpersist
from openpersist.server.audio import Ear
from openpersist.server.conversation import Conversation, _same
from openpersist.server.engine import (
    VLLM,
    EngineError,
    ModelServer,
    Piece,
    Reply,
    TooLong,
    TooMuch,
    Unavailable,
    Usage,
)

RATE = 24_000
PRESS = {
    "type": "function",
    "name": "press",
    "description": "Press a button",
    "parameters": {
        "type": "object",
        "properties": {"button": {"type": "string"}},
        "required": ["button"],
        "additionalProperties": False,
    },
}
FOREVER = object()  # a model that is still writing
WAIT = [{"name": "keep_watching", "arguments": "{}"}]


def press(button):
    return [{"name": "press", "arguments": json.dumps({"button": button})}]


class Talker(ModelServer):
    """Gives each answer in turn: a list of texts, calls or an error."""

    model, hears = "test", True

    def __init__(self, *answers):
        self.answers, self.prompts, self.tools, self.asked = list(answers), [], [], []
        self.recordings = 0

    async def complete(self, messages, max_tokens, customer="", session=""):
        """Writes down what was said."""
        self.recordings += 1
        return Reply(f"Words {self.recordings}")

    async def stream(
        self,
        messages,
        tools,
        customer="",
        session="",
        *,
        must_call=False,
        max_tokens=None,
        one_call=False,
        **_,
    ):
        self.asked.append((must_call, max_tokens))
        self.prompts.append(json.loads(json.dumps(messages)))
        self.tools.append([tool["name"] for tool in tools])
        for part in self.answers.pop(0):
            if isinstance(part, Exception):
                raise part
            if part is FOREVER:
                await asyncio.sleep(60)
            yield part


def sound(seconds, loud=True):
    """A hum, or silence."""
    level = 6_000 if loud else 0
    samples = (int(level * math.sin(i / 20)) for i in range(int(seconds * RATE)))
    return array("h", samples).tobytes()


async def speak(socket, pcm):
    for i in range(0, len(pcm), 9_600):  # 0.2 s each
        audio = base64.b64encode(pcm[i : i + 9_600]).decode()
        await send(socket, "input_audio_buffer.append", audio=audio)


async def speak_at_once(socket, pcm):
    """In one piece, so that how fast the pieces arrive does not decide how often the model is asked."""
    await send(socket, "input_audio_buffer.append", audio=base64.b64encode(pcm).decode())


async def type_text(socket, text):
    item = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}
    await send(socket, "conversation.item.create", item=item)


async def until(socket, type):
    """All events up to and including one of this type."""
    events = [await receive(socket)]
    while events[-1]["type"] != type:
        events.append(await receive(socket))
    return events


def the_call(events):
    return next(e for e in events if e["type"] == "response.function_call_arguments.done")


async def begin(socket, **settings):
    created = await receive(socket)
    await send(socket, "session.update", session={"instructions": "Help.", "tools": [PRESS], **settings})
    assert (await receive(socket))["type"] == "session.updated"
    return created["session"]


def kinds(message):
    return [part["type"] for part in message["content"]]


async def test_frames_speech_and_text_reach_the_model_together_and_text_and_a_call_come_back(store):
    engine = Talker(["On ", "it.", press("Export")], ["Done."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "one")
        await type_text(socket, "The left one.")
        await speak(socket, sound(0.4, loud=False) + sound(1) + sound(0.6, loud=False))
        events = await until(socket, "response.done")
        types = [e["type"] for e in events]
        # Writing down what was said runs next to the rest, and only has to be done before the answer's first part.
        written = types.index("conversation.item.input_audio_transcription.completed")
        assert written < types.index("response.output_item.added")
        del types[written]
        assert types == [
            "conversation.item.added",
            "conversation.item.done",
            "input_audio_buffer.speech_started",
            "input_audio_buffer.speech_stopped",
            "input_audio_buffer.committed",
            "conversation.item.added",
            "conversation.item.done",
            "response.created",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "conversation.item.added",
            "conversation.item.done",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "conversation.item.added",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "conversation.item.done",
            "response.done",
        ]
        started, stopped = (
            next(e for e in events if e["type"] == f"input_audio_buffer.speech_{x}")
            for x in ("started", "stopped")
        )
        assert 0 <= started["audio_start_ms"] < stopped["audio_end_ms"]
        call = the_call(events)
        assert (call["name"], json.loads(call["arguments"])) == ("press", {"button": "Export"})
        ids = [e[id] for e in events for id in ("event_id", "item_id", "response_id", "call_id") if e.get(id)]
        assert max(map(len, ids)) <= 32  # OpenAI's limit, which LiveKit's client holds others to
        assert [item["type"] for item in events[-1]["response"]["output"]] == ["message", "function_call"]

        await send(socket, "response.create")  # has to wait for the result
        await answer(socket, call, "pressed")
        assert (await until(socket, "response.output_text.done"))[-1]["text"] == "Done."

    system, user = engine.prompts[0]
    assert system["content"] == "Help."
    assert kinds(user) == ["image_url", "text", "input_audio", "text"]
    heard = base64.b64decode(user["content"][2]["input_audio"]["data"])
    with wave.open(io.BytesIO(heard)) as recording:
        assert recording.getframerate() == RATE
        assert 1.5 < recording.getnframes() / RATE < 2  # the second of sound, with a little silence around it
    assert engine.prompts[1][-1] == {
        "role": "tool",
        "tool_call_id": call["call_id"],
        "content": "pressed",
    }


async def test_it_keeps_watching_until_there_is_something_to_do(store):
    engine = Talker([WAIT], [WAIT], [press("Download")])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "Download it once it is ready.")
        for frame in ("busy", "still busy", "ready"):
            await show(socket, frame)
            await show(socket, frame)  # an unchanged screen is no reason to look again
            if frame == "busy":
                await send(socket, "response.create")
            done = (await until(socket, "response.done"))[-1]
        assert done["response"]["output"][0]["name"] == "press"
        await show(socket, "after")  # it no longer watches
        await asyncio.sleep(0.1)
    assert len(engine.prompts) == 3
    assert "once it is ready" in json.dumps(engine.prompts[2])  # still not answered, so still there
    assert json.dumps(engine.prompts[2]).count(IMAGE) == 1  # only the newest
    assert engine.tools[0] == ["press", "keep_watching"]
    hints = ["already waiting" in json.dumps(prompt) for prompt in engine.prompts]
    assert hints == [False, True, True]  # or each look would seem to be the first


async def test_a_model_that_waits_can_also_see_the_screen_before(store, monkeypatch):
    monkeypatch.setattr(Conversation, "shows_before", True)
    engine = Talker([WAIT], [WAIT], ["It is ready."], ["You are welcome."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "Tell me once it is ready.")
        for frame in ("one", "two", "three"):
            await show(socket, frame)
            if frame == "one":
                await send(socket, "response.create")
            await until(socket, "response.done")
        await type_text(socket, "Thank you.")
        await send(socket, "response.create")
        await until(socket, "response.done")
    first, second, third, last = (json.dumps(prompt[-1]) for prompt in engine.prompts)
    assert [text.count(IMAGE) for text in (first, second, third)] == [1, 2, 2]
    assert second.index("last looked") < second.index("screen now") < second.index("already waiting")
    pictures = [[p for p in prompt[-1]["content"] if p["type"] == "image_url"] for prompt in engine.prompts]
    assert pictures[1] == [pictures[0][0], pictures[2][0]]  # the one before, and the one after it
    assert "last looked" not in last


async def test_it_goes_on_watching_after_an_answer_that_was_cut_off_with_nothing_in_it(store):
    engine = Talker([WAIT], [TooLong("the answer was too long")], [press("Download")])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "Download it once it is ready.")
        await show(socket, "busy")
        await send(socket, "response.create")
        for status, frame in (("completed", "still busy"), ("incomplete", "ready"), ("completed", None)):
            done = (await until(socket, "response.done"))[-1]["response"]
            assert done["status"] == status
            if frame:
                await show(socket, frame)
        assert done["output"][0]["name"] == "press"


async def test_something_new_that_is_asked_is_not_taken_for_another_look(store):
    engine = Talker([WAIT], ["Blue."], [WAIT], ["It opened."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "one")
        await type_text(socket, "Tell me when it opens.")
        await send(socket, "response.create")
        await until(socket, "response.done")
        await type_text(socket, "Which colour is it?")
        await send(socket, "response.create")
        await until(socket, "response.done")
        await send(socket, "response.create")  # go on watching
        await until(socket, "response.done")
        await show(socket, "two")
        await until(socket, "response.done")
    assert ["already waiting" in json.dumps(prompt) for prompt in engine.prompts] == [
        False,
        False,
        False,
        True,
    ]


async def test_a_prompt_never_ends_with_the_models_own_words(store):
    engine = Talker(["Hello."], ["Still here."], ["Yes."], ["And I see it."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "hi")
        for _ in range(3):
            await send(socket, "response.create")
            await until(socket, "response.done")
        await show(socket, "one")
        await send(socket, "response.create")
        await until(socket, "response.done")
    assert [prompt[-1]["role"] for prompt in engine.prompts] == ["user"] * 4
    assert "Nothing is new" in json.dumps(engine.prompts[1][-1])
    assert "Nothing is new" not in json.dumps(engine.prompts[3])  # said once, and not kept


async def test_a_wrong_choice_to_wait_gets_another_chance(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.LOOK_AGAIN", 0.1)
    engine = Talker([WAIT], ["There it is."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "still")
        await send(socket, "response.create")
        await until(socket, "response.output_text.done")
    first, second = engine.prompts
    assert second[:-1] == first[:-1]
    assert second[-1]["content"][: len(first[-1]["content"])] == first[-1]["content"]


@pytest.mark.parametrize(
    "bad",
    [
        [{"name": "press", "arguments": "{}"}],
        [{"name": "explode", "arguments": "{}"}],
        [{"name": "press", "arguments": "{"}],
        EngineError("model server unreachable"),
    ],
)
async def test_a_bad_answer_never_becomes_an_action_and_can_be_tried_again(store, bad):
    tries = 1 if isinstance(bad, Exception) else 2  # a wrong call is asked for once more
    engine = Talker(*[[bad]] * tries, ["Hello."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "one")
        await type_text(socket, "hi")
        await send(socket, "response.create")
        events = await until(socket, "error")
        assert "response.function_call_arguments.done" not in [e["type"] for e in events]
        assert events[-2]["response"]["status"] == "failed"
        await send(socket, "response.create")
        assert (await until(socket, "response.done"))[-1]["response"]["status"] == "completed"
    assert engine.prompts[0] == engine.prompts[-1]


@pytest.mark.parametrize("long", [False, True])
async def test_an_answer_waits_for_a_model_server_that_is_away(store, monkeypatch, long):
    """Opensky ends its session at any error, so a server that is soon back is not worth one."""
    if long:
        monkeypatch.setattr("openpersist.server.conversation.TELL_AFTER", 0)
    monkeypatch.setattr("openpersist.server.conversation.TRY_AGAIN", 0.01)
    engine = Talker([Unavailable("away")], [Unavailable("away")], ["Hello."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "hi")
        await send(socket, "response.create")
        events = await until(socket, "response.done")
    assert [e["type"] for e in events].count("error") == long
    assert events[-1]["response"]["status"] == "completed"


async def test_what_was_asked_while_the_server_was_away_is_answered_once(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.TRY_AGAIN", 0.05)
    engine = Talker(*[[Unavailable("away")]] * 4, ["One, two."], ["Three."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        for text in ("one?", "two?"):
            await type_text(socket, text)
            await send(socket, "response.create")
            if text == "one?":
                await until(socket, "response.created")
        first = (await until(socket, "response.done"))[-1]["response"]
        second = (await until(socket, "response.done"))[-1]["response"]
        await type_text(socket, "three?")
        await send(socket, "response.create")
        third = (await until(socket, "response.done"))[-1]["response"]
    assert [r["status"] for r in (first, second, third)] == ["completed"] * 3
    assert [len(r["output"]) for r in (first, second, third)] == [1, 0, 1]
    assert "two?" in json.dumps(engine.prompts[4])
    assert "Go on" not in json.dumps(engine.prompts)


async def test_a_model_that_wakes_up_in_time_is_no_error(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.TRY_AGAIN", 0.01)
    engine = Talker(*[[Unavailable("starting")]] * 4, ["Hello."])
    engine.sleeps, engine.wake = True, lambda: None
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "hi")
        await send(socket, "response.create")
        events = await until(socket, "response.done")
    assert "error" not in [e["type"] for e in events]
    assert events[-1]["response"]["status"] == "completed"


async def test_what_was_confirmed_is_kept_and_not_added_twice(store):
    engine = Talker(["Hello."])
    content = [{"type": "input_text", "text": "My name is Ada."}]
    item = {"id": "one", "type": "message", "role": "user", "content": content}
    async with serving(engine, store=store) as url:
        async with connect(url) as socket:
            session = await begin(socket)
            await send(socket, "conversation.item.create", item=item)
            await until(socket, "conversation.item.done")
        async with connect(f"{url}&session={session['id']}") as socket:
            await receive(socket)
            await send(socket, "conversation.item.create", item=item)
            await send(socket, "response.create")
            await until(socket, "response.done")
    assert json.dumps(engine.prompts[0]).count("Ada") == 1


async def test_what_was_said_out_loud_is_kept_in_words(store):
    engine = Talker(*[["ok"]] * 8)
    listening = {"turn_detection": None}
    async with serving(engine, store=store) as url:
        async with connect(url) as socket:
            session = await begin(socket, audio={"input": listening})
            for i in range(7):
                await speak(socket, sound(0.2))
                await send(socket, "input_audio_buffer.commit")
                await send(socket, "response.create")
                events = await until(socket, "response.done")
                assert f"Words {i + 1}" in [event.get("transcript") for event in events]
        shown = json.dumps(engine.prompts[-1])
        assert (
            all(shown.count(f"Words {i + 1}") == 1 for i in range(7)) and shown.count('"input_audio":') == 2
        )
        async with connect(f"{url}&session={session['id']}") as socket:
            await receive(socket)
            await send(socket, "response.create")
            await until(socket, "response.done")
    assert all(f"Words {i + 1}" in json.dumps(engine.prompts[-1]) for i in range(7))


async def test_nothing_is_written_down_if_the_client_says_so(store):
    engine = Talker(["ok"], ["ok"])
    listening = {"turn_detection": None, "transcription": None}
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, audio={"input": listening})
        for _ in range(2):
            await speak(socket, sound(0.2))
            await send(socket, "input_audio_buffer.commit")
            await send(socket, "response.create")
            await until(socket, "response.done")
    assert engine.recordings == 0


async def test_a_cancel_that_comes_too_late_has_the_code_that_apps_look_for(store):
    async with serving(Talker(), store=store) as url, connect(url) as socket:
        await begin(socket)
        await send(socket, "response.cancel")
        assert (await receive(socket))["error"]["code"] == "response_cancel_not_active"


async def test_an_answer_can_be_stopped_right_after_it_was_asked_for(store):
    engine = Talker(["Yes?"])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "Tell me a story.")
        for _ in range(20):
            await socket.send('{"type": "response.create", "response": {"max_output_tokens": 99}}')
            await socket.send('{"type": "response.cancel"}')
            events = [e for e in await until(socket, "response.done") if e["type"].startswith("response.")]
            assert [e["type"] for e in events] == ["response.created", "response.done"]
            assert events[0]["response"]["id"] == events[1]["response"]["id"]
            assert events[1]["response"]["status"] == "cancelled"
        assert not engine.prompts
        await send(socket, "response.create")
        assert (await until(socket, "response.done"))[-1]["response"]["status"] == "completed"
        await send(socket, "response.cancel")
        assert (await receive(socket))["error"]["code"] == "response_cancel_not_active"


async def test_speech_has_the_id_of_its_item_from_the_start(store):
    async with serving(Talker(["One."], ["Two."]), store=store) as url, connect(url) as socket:
        await begin(socket)
        spoken = []
        for _ in range(2):
            await speak(socket, sound(1) + sound(0.6, loud=False))
            events = await until(socket, "response.done")
            named = [e["item_id"] for e in events if e["type"].startswith("input_audio_buffer.")]
            assert len(named) == 3 and len(set(named)) == 1
            spoken.append(named[0])
        assert spoken[0] != spoken[1]


async def test_an_app_that_clears_the_sound_whenever_speech_starts_is_told_once_and_answered(store):
    async with serving(Talker(["Yes."]), store=store) as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(0.4))
        await until(socket, "input_audio_buffer.speech_started")
        await send(socket, "input_audio_buffer.clear")
        await speak(socket, sound(1) + sound(0.6, loud=False))
        events = await until(socket, "response.done")
        assert "input_audio_buffer.speech_started" not in [e["type"] for e in events]


async def test_audio_without_turn_detection_waits_for_commit_and_response_create(store):
    engine = Talker(["Heard."])
    listening = {"format": {"type": "audio/pcm", "rate": RATE}, "turn_detection": None}
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, audio={"input": listening})
        await speak(socket, sound(35))
        await send(socket, "input_audio_buffer.commit")
        assert (await receive(socket))["type"] == "input_audio_buffer.committed"
        await send(socket, "response.create")
        await until(socket, "response.done")
    assert kinds(engine.prompts[0][-1]) == ["input_audio", "input_audio", "text"]  # at most 30 seconds each


@pytest.mark.parametrize("why", ["client_cancelled", "turn_detected"])
async def test_an_answer_can_be_stopped_and_what_was_written_is_remembered(store, why):
    engine = Talker(["Once upon a", FOREVER], ["Yes?"])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "Tell me a story.")
        await send(socket, "response.create")
        await until(socket, "response.output_text.delta")
        if why == "client_cancelled":
            await send(socket, "response.cancel")
        else:
            await speak(socket, sound(0.4))
        response = (await until(socket, "response.done"))[-1]["response"]
        assert (response["status"], response["status_details"]["reason"]) == ("cancelled", why)
        assert response["output"][0]["content"][0]["text"] == "Once upon a"
        if why == "client_cancelled":
            await type_text(socket, "Wait.")
            await send(socket, "response.create")
        else:
            await speak(socket, sound(0.6, loud=False))
        await until(socket, "response.done")
    assert [m["role"] for m in engine.prompts[1]] == ["system", "user", "assistant", "user"]
    assert engine.prompts[1][2]["content"] == "Once upon a"


async def test_speech_leaves_an_answer_alone_if_the_client_says_so(store):
    engine = Talker(["Once ", "upon a time."])
    turns = {"type": "server_vad", "interrupt_response": False, "create_response": False}
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, audio={"input": {"turn_detection": turns}})
        await speak(socket, sound(0.4) + sound(0.6, loud=False))
        await until(socket, "conversation.item.done")
        await send(socket, "response.create")
        *before, _ = await until(socket, "response.created")
        assert {e["type"] for e in before} <= {"conversation.item.input_audio_transcription.completed"}
        await speak(socket, sound(0.4))
        assert (await until(socket, "response.done"))[-1]["response"]["status"] == "completed"


async def test_instructions_for_one_answer_and_a_picture_in_a_message(store):
    engine = Talker(["Hi.", Usage(900, 700, 3)], ["Hi."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        content = [{"type": "input_text", "text": "Look"}, {"type": "input_image", "image_url": IMAGE + "a"}]
        item = {"id": "mine", "type": "message", "role": "user", "content": content}
        await send(socket, "conversation.item.create", item=item)
        assert (await receive(socket))["item"]["id"] == "mine"
        await send(socket, "response.create", response={"instructions": "Be brief."})
        usage = (await until(socket, "response.done"))[-1]["response"]["usage"]
        assert (usage["input_tokens"], usage["total_tokens"]) == (900, 903)
        assert usage["input_token_details"]["cached_tokens"] == 700
        await send(socket, "response.create")
        await until(socket, "response.done")
    assert [p[0]["content"] for p in engine.prompts] == ["Be brief.", "Help."]
    assert kinds(engine.prompts[1][1]) == ["text", "image_url"]


async def test_a_model_is_not_given_what_it_cannot_take(store):
    engine = Talker()
    engine.hears = engine.calls_tools = False
    async with serving(engine, store=store) as url, connect(url) as socket:
        await receive(socket)
        await speak(socket, sound(0.2))
        assert "no audio" in (await receive(socket))["error"]["message"]
        await send(socket, "session.update", session={"tools": [PRESS]})
        assert "can't call tools" in (await receive(socket))["error"]["message"]


async def test_a_long_session_keeps_only_the_newest_frame_and_the_latest_recordings(store):
    engine = Talker(*[["ok"]] * 20)
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, audio={"input": {"turn_detection": None}})
        for i in range(20):
            await show(socket, f"frame{i}.")
            await speak(socket, sound(0.2))
            await send(socket, "input_audio_buffer.commit")
            await send(socket, "response.create")
            await until(socket, "response.done")
    for i, prompt in enumerate(engine.prompts):
        text = json.dumps(prompt)
        assert text.count(IMAGE) == 1 and text.count('"input_audio":') <= 6
        assert f"frame{i}." in text


async def test_the_users_pictures_and_the_frame_together_stay_within_the_limit(store):
    engine = Talker(["ok"], ["ok"])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        for i in range(6):
            picture = {"type": "input_image", "image_url": IMAGE + f"picture{i}"}
            item = {"type": "message", "role": "user", "content": [picture]}
            await send(socket, "conversation.item.create", item=item)
        await send(socket, "response.create")
        await until(socket, "response.done")
        await show(socket, "frame.")
        await send(socket, "response.create")
        await until(socket, "response.done")
    before, after = (json.dumps(prompt) for prompt in engine.prompts)
    assert before.count(IMAGE) == 6
    assert after.count(IMAGE) == 2 and "picture5" in after and "frame." in after


async def test_the_newest_frame_and_the_users_pictures_stay_until_they_are_replaced(store):
    engine = Talker(*[["ok"]] * 3)
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        picture = {"type": "input_image", "image_url": IMAGE + "picture"}
        item = {"type": "message", "role": "user", "content": [picture]}
        await send(socket, "conversation.item.create", item=item)
        for frame in ("frame1.", None, "frame2."):
            if frame == "frame2.":
                await type_text(socket, "And now?")
            if frame:
                await show(socket, frame)
            await send(socket, "response.create")
            await until(socket, "response.done")
    prompts = [json.dumps(prompt) for prompt in engine.prompts]
    assert ["frame1." in p for p in prompts] == [True, True, False]
    assert "frame2." in prompts[2] and all("picture" in p for p in prompts)


async def test_a_long_run_of_calls_does_not_forget_what_was_asked(store):
    engine = Talker(*[[press("Next")]] * 100)
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "Stop at the red page.")
        for _ in range(100):
            await send(socket, "response.create")
            await answer(socket, the_call(await until(socket, "response.done")), "pressed")
    assert all("red page" in json.dumps(prompt) for prompt in engine.prompts)
    assert max(len(prompt) for prompt in engine.prompts) <= 63
    for prompt in engine.prompts:
        roles = [m["role"] for m in prompt]
        assert all(roles[i - 1] == "assistant" for i, role in enumerate(roles) if role == "tool")


async def test_a_long_run_of_calls_does_not_forget_what_was_said_aloud(store):
    """Some chat templates, such as Qwen's, also refuse a conversation in which the user says nothing."""
    engine = Talker(*[[press("Next")]] * 101)
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(1) + sound(0.6, loud=False))
        for _ in range(100):
            await answer(socket, the_call(await until(socket, "response.done")), "pressed")
            await send(socket, "response.create")
    assert all("Words 1" in json.dumps(prompt) for prompt in engine.prompts)


async def test_a_model_that_repeats_its_call_is_heard_once(store):
    """The client saw the second one begin, so it is told that nothing comes of it."""
    written = [Piece(i, "press", press("Export")[0]["arguments"]) for i in range(2)]
    engine = Talker(["I press it.", *written, press("Export")])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "Export it.")
        await send(socket, "response.create")
        events = await until(socket, "response.done")
    ends = [
        e["item"]["status"]
        for e in events
        if e["type"] == "response.output_item.done" and "name" in e["item"]
    ]
    assert sorted(ends) == ["completed", "incomplete"]
    assert [i["type"] for i in events[-1]["response"]["output"]] == ["message", "function_call"]


class Small(Talker):
    """Takes so many letters, and says so as llama.cpp does, or cuts its answer short if it knows no better."""

    def __init__(self, *answers, most):
        super().__init__(*answers)
        self.most, self.refused = most, 0

    async def stream(self, messages, *args, **more):
        size = len(json.dumps(messages))
        if size > self.most:
            self.refused += 1
            raise TooMuch("the session is too long for the model")
        async for part in super().stream(messages, *args, **more):
            yield part
        yield Usage(size, 0, 0)


@pytest.mark.parametrize("known", [True, False])
async def test_a_session_goes_on_when_it_grows_too_long_for_the_model(store, known):
    engine = Small(*[["Yes."], [press("Next")]] * 20, most=12_000)
    engine.context = engine.most if known else None
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        for i in range(40):
            await type_text(socket, f"Page {i}. " + "word " * 200)
            await send(socket, "response.create")
            events = await until(socket, "response.done")
            assert events[-1]["response"]["status"] == "completed"
            if i % 2:
                await answer(socket, the_call(events), "pressed")
        assert not any(e["type"] == "error" for e in events)
        assert bool(engine.refused) != known
        assert all(f"Page {i}." in json.dumps(prompt[-1]) for i, prompt in enumerate(engine.prompts))

        await type_text(socket, "word " * 3_000)  # nothing can make this fit
        await send(socket, "response.create")
        events = await until(socket, "error")
        assert "Delete some of it" in events[-1]["error"]["message"]
        said = next(e["item"] for e in events if "item" in e and e["item"].get("role") == "user")
        await send(socket, "conversation.item.delete", item_id=said["id"])
        engine.answers.append(["Fine."])
        await type_text(socket, "Go on.")
        await send(socket, "response.create")
        assert (await until(socket, "response.output_text.done"))[-1]["text"] == "Fine."


async def test_an_answer_that_ran_out_of_room_makes_room_for_the_next(store):
    engine = Talker(["One."], ["Two."], ["Thr", Usage(990, 0, 10), TooLong("too long")], ["Four."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        for name in ("a", "b", "c", "d"):
            await type_text(socket, name)
            await send(socket, "response.create")
            await until(socket, "response.done")
    assert engine.context == 1_000
    assert "One." in json.dumps(engine.prompts[2])
    assert "One." not in json.dumps(engine.prompts[3])


async def test_picks_up_with_tools_words_and_an_unconfirmed_call(store):
    engine = Talker([press("Export")], ["Welcome back."])
    async with serving(engine, store=store) as url:
        async with connect(url) as socket:
            listening = {"format": {"type": "audio/pcm", "rate": 16_000}}
            session = await begin(socket, audio={"input": listening})
            await type_text(socket, "Export it")
            await send(socket, "response.create")
            call = the_call(await until(socket, "response.done"))
        async with connect(f"{url}&session={session['id']}") as socket:
            again = (await receive(socket))["session"]
            assert again["tools"] == [PRESS]
            assert again["audio"]["input"]["format"]["rate"] == 16_000
            assert [c["call_id"] for c in again["unconfirmed_calls"]] == [call["call_id"]]
            await answer(socket, call)
            await send(socket, "response.create")
            await until(socket, "response.done")
    assert [m["role"] for m in engine.prompts[1]] == ["system", "user", "assistant", "tool"]
    assert "Export it" in json.dumps(engine.prompts[1])


@pytest.mark.parametrize(
    "event",
    [
        {"type": "session.update", "session": {"output_modalities": ["smell"]}},
        {"type": "session.update", "session": {"tool_choice": {"type": "function", "name": "missing"}}},
        {"type": "session.update", "session": {"max_output_tokens": 0}},
        {"type": "session.update", "session": {"tools": [{"type": "function", "name": "keep_watching"}]}},
        {"type": "session.update", "session": {"tools": [{**PRESS, "parameters": {"type": "nonsense"}}]}},
        {"type": "session.update", "session": {"audio": {"input": {"format": {"type": "audio/opus"}}}}},
        {
            "type": "session.update",
            "session": {"audio": {"input": {"turn_detection": {"type": "server_vad", "threshold": 2}}}},
        },
        {"type": "input_audio_buffer.append", "audio": "not base64!"},
        {"type": "input_audio_buffer.append", "audio": "AAAA"},
        {"type": "input_audio_buffer.commit"},
        {"type": "response.cancel"},
        {"type": "response.create", "response": {"conversation": "none"}},
        {"type": "response.create", "response": {"metadata": {"a": 1}}},
        {"type": "conversation.item.delete", "item_id": "missing"},
        {"type": "conversation.item.retrieve"},
        {"type": "conversation.item.create", "item": {"type": "message", "role": "system", "content": []}},
        {"type": "input_image_buffer.append", "image": "https://example.com/a.png"},
        {"type": "conversation.item.create", "item": {"type": "function_call_output", "call_id": "x"}},
        {"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [1]}},
    ],
)
async def test_bad_events_get_an_error_and_keep_the_session(store, event):
    async with serving(Talker(), store=store) as url, connect(url) as socket:
        await receive(socket)
        await socket.send(json.dumps(event))
        assert (await receive(socket))["error"]["type"] == "invalid_request_error"
        await send(socket, "session.update", session={"instructions": "still here"})
        assert (await receive(socket))["session"]["instructions"] == "still here"


def test_a_click_of_the_mouse_is_not_speech():
    ear = Ear(RATE)
    pcm = sound(0.5, loud=False) + sound(0.06) + sound(1, loud=False)
    assert list(ear.hear(pcm)) == []
    assert ear.seconds < 0.5  # silence does not pile up


async def test_what_the_model_server_streams_becomes_text_and_whole_calls():
    deltas = [
        {"role": "assistant", "content": "On "},
        {"content": "it."},
        {"tool_calls": [{"index": 0, "id": "x", "function": {"name": "press", "arguments": ""}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": '{"button": '}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": '"Export"}'}}]},
    ]
    used = {"prompt_tokens": 9, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 6}}
    events = [{"choices": [{"delta": d}]} for d in deltas] + [{"choices": [], "usage": used}]
    lines = [f"data: {json.dumps(e)}\n\n" for e in events]
    asked = []

    def reply(request):
        asked.append(json.loads(request.content))
        return httpx.Response(200, text="".join([*lines, "data: [DONE]\n\n"]))

    engine = VLLM("https://example.com", "m")
    engine._http._transport = httpx.MockTransport(reply)
    engine._http._mounts = {}
    tool = {name: PRESS[name] for name in ("name", "description", "parameters")}
    parts = [part async for part in engine.stream([], [tool], customer="acme")]
    pieces = [Piece(0, "press", '{"button": '), Piece(0, "press", '"Export"}')]
    assert parts == ["On ", "it.", *pieces, press("Export"), Usage(9, 6, 4)]
    assert asked[0]["tools"][0]["function"]["strict"] is True
    assert asked[0]["cache_salt"] == "acme"


async def test_a_silent_answer_is_followed_by_another_look(store):
    engine = Talker([Usage(10, 0, 3)], ["The title is REPORT."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "one")
        await send(socket, "response.create")
        assert (await until(socket, "response.done"))[-1]["response"]["output"] == []
        await show(socket, "two")
        assert (await until(socket, "response.output_text.done"))[-1]["text"] == "The title is REPORT."


async def test_the_model_sees_what_its_own_steps_changed_but_no_screen_from_before_the_request(store):
    """With only the newest screen, Gemma 4 12B went on pressing after its job was done."""
    engine = Talker(["Hello."], *[[press(x)] for x in "abcdefg"], ["Done."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "before.")
        await send(socket, "response.create")
        await until(socket, "response.done")
        await type_text(socket, "Press them all.")
        for i in range(8):
            await show(socket, f"step{i}.")
            await send(socket, "response.create")
            events = await until(socket, "response.done")
            if i < 7:
                await answer(socket, the_call(events))
    names = ["before.", *(f"step{i}." for i in range(8))]
    seen = [[name for name in names if IMAGE + name in json.dumps(prompt)] for prompt in engine.prompts]
    assert seen[0] == names[:1]
    # Taking one away makes the model read all that came after it again. So several go at once, when six are there.
    assert [(steps[0], len(steps)) for steps in seen[1:]] == [
        *(("step0.", n) for n in range(1, 7)),
        *(("step4.", n) for n in (3, 4)),
    ]


async def test_an_app_can_have_the_model_see_only_the_newest_screen(store):
    engine = Talker(*[[press("a")]] * 4, ["Done."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        for wrong in (0, True, "1"):
            await send(socket, "session.update", session={"screens": wrong})
            assert "screens" in (await until(socket, "error"))[-1]["error"]["message"]
        await send(socket, "session.update", session={"screens": 1})
        session = (await until(socket, "session.updated"))[-1]["session"]
        assert (session["screens"], session["not_supported"]) == (1, [])
        await type_text(socket, "Press a until it is done.")
        for i in range(5):
            await show(socket, f"step{i}.")
            await send(socket, "response.create")
            events = await until(socket, "response.done")
            if i < 4:
                await answer(socket, the_call(events))
    seen = [[i for i in range(5) if f"{IMAGE}step{i}." in json.dumps(prompt)] for prompt in engine.prompts]
    assert seen == [[0], [1], [2], [3], [4]]


async def test_an_app_can_have_one_call_at_a_time(store):
    engine = Talker([[press("a")[0], press("b")[0]]], [press("c")])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await send(socket, "session.update", session={"parallel_tool_calls": False})
        session = (await until(socket, "session.updated"))[-1]["session"]
        assert (session["parallel_tool_calls"], session["not_supported"]) == (False, [])
        await type_text(socket, "Press a and b.")
        await send(socket, "response.create")
        [call] = [
            item
            for item in (await until(socket, "response.done"))[-1]["response"]["output"]
            if item["type"] == "function_call"
        ]
        assert json.loads(call["arguments"]) == json.loads(press("a")[0]["arguments"])


async def test_steps_make_room_for_the_users_pictures(store):
    engine = Talker(*[[press("a")]] * 3, ["Done."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        content = [{"type": "input_image", "image_url": IMAGE + f"picture{i}."} for i in range(5)]
        item = {"type": "message", "role": "user", "content": content}
        await send(socket, "conversation.item.create", item=item)
        for i in range(4):
            await show(socket, f"step{i}.")
            await send(socket, "response.create")
            events = await until(socket, "response.done")
            if i < 3:
                await answer(socket, the_call(events))
    last = json.dumps(engine.prompts[-1])
    assert last.count(IMAGE) == 6 and "step3." in last and all(f"picture{i}." in last for i in range(5))


class Writer(Talker):
    """Takes its time to write things down, or fails."""

    def __init__(self, *answers, fails=False):
        super().__init__(*answers)
        self.go, self.asked_to_write, self.fails = asyncio.Event(), asyncio.Event(), fails

    async def complete(self, *args, **options):
        self.asked_to_write.set()
        await self.go.wait()
        if self.fails:
            raise EngineError("no")
        return await super().complete(*args, **options)


SPOKEN = sound(0.5) + sound(0.6, loud=False)


async def test_an_answer_sees_the_recording_and_what_was_written_down(store):
    engine = Writer(["Hi."], ["Bye."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, SPOKEN)
        await engine.asked_to_write.wait()
        await asyncio.sleep(0.1)
        assert engine.prompts == []
        engine.go.set()
        types = [e["type"] for e in await until(socket, "response.done")]
        written = types.index("conversation.item.input_audio_transcription.completed")
        assert types.index("response.created") < written < types.index("response.output_text.delta")
        await type_text(socket, "Bye")
        await send(socket, "response.create")
        await until(socket, "response.done")
    for prompt in engine.prompts:  # the same in the history, so that the model server still knows it
        assert kinds(prompt[1]) == ["input_audio", "text"]
        assert prompt[1]["content"][1]["text"] == "(What the user just said, written down: Words 1)"


@pytest.mark.parametrize("fails", [True, False])
async def test_an_answer_does_without_the_words_if_they_fail_or_take_too_long(store, monkeypatch, fails):
    monkeypatch.setattr("openpersist.server.conversation.WAIT_FOR_WORDS", 0.2)
    engine = Writer(["Hi."], fails=fails)
    if fails:
        engine.go.set()
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, SPOKEN)
        assert (await until(socket, "response.done"))[-1]["response"]["status"] == "completed"
        if not fails:  # they are still kept for later
            engine.go.set()
            await until(socket, "conversation.item.input_audio_transcription.completed")
    assert kinds(engine.prompts[0][1]) == ["input_audio"]


async def test_without_transcripts_nothing_is_waited_for(store):
    engine = Writer(["Hi."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, audio={"input": {"transcription": None}})
        await speak(socket, SPOKEN)
        await until(socket, "response.done")
    assert not engine.asked_to_write.is_set() and kinds(engine.prompts[0][1]) == ["input_audio"]


async def test_speaking_on_while_it_is_written_down_leads_to_one_answer_to_both(store):
    engine = Writer(["Hi."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, SPOKEN)
        await engine.asked_to_write.wait()
        await until(socket, "response.created")
        await speak(socket, SPOKEN)
        assert (await until(socket, "response.done"))[-1]["response"]["status"] == "cancelled"
        engine.go.set()
        assert (await until(socket, "response.done"))[-1]["response"]["status"] == "completed"
    assert [kinds(prompt[1]) for prompt in engine.prompts] == [["input_audio", "text", "input_audio", "text"]]


async def test_a_break_between_the_words_and_the_answer_loses_and_repeats_nothing(store):
    engine = Talker([FOREVER], ["Hi."])
    async with serving(engine, store=store) as url:
        async with connect(url) as socket:
            session = await begin(socket)
            await speak(socket, SPOKEN)
            await until(socket, "conversation.item.input_audio_transcription.completed")
        async with connect(f"{url}&session={session['id']}") as socket:
            await receive(socket)
            await send(socket, "response.create")
            await until(socket, "response.done")
    assert json.dumps(engine.prompts[-1]).count("Words 1") == 1 and engine.recordings == 1


async def test_a_frame_with_an_event_id_is_confirmed(store):
    async with serving(Talker(), store=store) as url, connect(url) as socket:
        await begin(socket)
        await send(socket, "input_image_buffer.append", image=IMAGE + "a", event_id="mine")
        assert (await receive(socket))["type"] == "input_image_buffer.appended"


async def test_words_are_written_down_once_the_model_server_is_back(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.TRY_AGAIN", 0.05)

    class Away(Talker):
        async def complete(self, *args, **options):
            if len(self.asked) < 1:
                raise Unavailable("away")
            return await super().complete(*args, **options)

    monkeypatch.setattr("openpersist.server.conversation.WAIT_FOR_WORDS", 0.2)
    async with serving(Away(["Hi."]), store=store) as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, SPOKEN)
        events = await until(socket, "conversation.item.input_audio_transcription.completed")
        assert "response.output_text.done" in [e["type"] for e in events]


class Scribe(ModelServer):
    """Writes speech down for a model that doesn't hear. Gives each answer in turn."""

    model = "writer"

    def __init__(self, *answers):
        self.answers = list(answers)

    async def write_down(self, recordings, customer="", session=""):
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return Reply(answer)


def deaf(*answers, ears):
    engine = Talker(*answers)
    engine.hears, engine.ears = False, ears
    return engine


async def test_a_model_that_does_not_hear_gets_the_words_and_never_the_sound(store):
    engine = deaf(["Done."], ["Yes."], ears=Scribe("Open the file.", "Is it open?"))
    async with serving(engine, store=store) as url:
        async with connect(url) as socket:
            listening = {"input": {"transcription": None}}
            session = await begin(socket, audio=listening)
            assert "transcription" in (await until(socket, "error"))[-1]["error"]["message"]
            await speak(socket, sound(1) + sound(0.6, loud=False))
            events = await until(socket, "response.done")
            [heard] = [e for e in events if e["type"].endswith("transcription.completed")]
            assert heard["transcript"] == "Open the file."
        async with connect(f"{url}&session={session['id']}") as socket:
            await receive(socket)
            await speak(socket, sound(1) + sound(0.6, loud=False))
            await until(socket, "response.done")
    assert engine.prompts[0][-1]["content"] == [{"type": "text", "text": "Open the file."}]
    said = [m["content"] for m in engine.prompts[1] if m["role"] == "user"]
    assert said == [[{"type": "text", "text": t}] for t in ("Open the file.", "Is it open?")]


async def test_a_model_that_does_not_hear_waits_until_the_words_are_there(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.TELL_AFTER", 0)
    engine = deaf(
        ["Done."], ["Pardon?"], ears=Scribe(Unavailable("away"), "Go on.", EngineError("too short"))
    )
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(1) + sound(0.6, loud=False))
        events = await until(socket, "response.done")
        assert [e["error"]["message"] for e in events if e["type"] == "error"] == [
            "speech can't be written down right now. The answer comes once it can"
        ]
        assert engine.prompts[0][-1]["content"] == [{"type": "text", "text": "Go on."}]
        await speak(socket, sound(1) + sound(0.6, loud=False))
        events = await until(socket, "response.done")
        assert any(e["type"] == "conversation.item.input_audio_transcription.failed" for e in events)
        assert "could not be written down" in engine.prompts[1][-1]["content"][0]["text"]


def written(name, *pieces, call=0):
    """A call as a model server sends it: in pieces, and then as a whole."""
    whole = [{"name": name, "arguments": "".join(pieces)}]
    return [*(Piece(call, name, piece) for piece in pieces), whole]


async def test_a_call_is_seen_while_the_model_writes_it(store):
    pieces = [Piece(0, "press", part) for part in ('{"button": ', '"Exp', 'ort"')]
    engine = Talker(["On it.", *pieces, FOREVER], written("press", '{"button": ', '"Export"}'))
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await send(socket, "response.create")
        events = [await receive(socket) for _ in range(8)]
        types = [e["type"] for e in events]
        assert types[4:] == ["response.output_item.added", *["response.function_call_arguments.delta"] * 3]
        assert [e["output_index"] for e in events[4:]] == [1] * 4
        assert "".join(e["delta"] for e in events[5:]) == '{"button": "Export"'
        await send(socket, "response.cancel")
        events = await until(socket, "response.done")
        [dropped] = [
            e["item"]
            for e in events
            if e.get("item", {}).get("status") == "incomplete" and "name" in e["item"]
        ]
        assert dropped["arguments"] == '{"button": "Export"'
        assert [item["type"] for item in events[-1]["response"]["output"]] == ["message"]

        await send(socket, "response.create")
        events = await until(socket, "response.done")
        call = the_call(events)
        about = [e for e in events if e.get("call_id") == call["call_id"]]
        assert [e.get("delta") for e in about] == ['{"button": ', '"Export"}', None]
        assert {e["item_id"] for e in about} == {events[-1]["response"]["output"][0]["id"]}
    assert "press" not in json.dumps(engine.prompts[1])  # the model never called it


@pytest.mark.parametrize("trouble", ["wrong", "away"])
async def test_a_call_that_is_begun_again_is_dropped_first(store, trouble):
    first = (
        written("press", '{"knob"', ": 1}")
        if trouble == "wrong"
        else [Piece(0, "press", "{"), Unavailable("x")]
    )
    engine = Talker(first, written("press", '{"button": "Export"}'))
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await send(socket, "response.create")
        events = await until(socket, "response.done")
    ends = [e["item"] for e in events if e["type"] == "response.output_item.done"]
    assert [item["status"] for item in ends] == ["incomplete", "completed"]
    assert ends[0]["call_id"] != ends[1]["call_id"] == the_call(events)["call_id"]
    assert [item["id"] for item in events[-1]["response"]["output"]] == [ends[1]["id"]]


async def test_a_choice_to_wait_is_not_shown_while_it_is_written(store):
    engine = Talker(written("keep_watching", "{", "}"), ["Now."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "one")
        await send(socket, "response.create")
        events = await until(socket, "response.done")
        assert [e["type"] for e in events] == ["response.created", "response.done"]


async def test_a_call_that_swallowed_the_next_one_is_asked_for_once_more(store):
    """Ministral 3 8B did this after a click in Freefall, which then typed it into the app."""
    wrong = [{"name": "press", "arguments": json.dumps({"button": 'OK"]}[TOOL_CALLS]find[ARGS]{'})}]
    engine = Talker([wrong], [press("OK")])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "Press OK.")
        await send(socket, "response.create")
        call = the_call(await until(socket, "response.done"))
        assert json.loads(call["arguments"]) == {"button": "OK"}


async def test_a_wrong_call_is_asked_for_once_more_and_never_passed_on(store):
    wrong = [{"name": "press", "arguments": '{"knob": 1}'}]
    engine = Talker([wrong, Usage(5, 0, 1)], [press("Export"), Usage(6, 0, 1)], [wrong], [wrong])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "Export it.")
        await send(socket, "response.create")
        events = await until(socket, "response.done")
        call = the_call(events)
        assert json.loads(call["arguments"]) == {"button": "Export"}
        assert events[-1]["response"]["usage"]["input_tokens"] == 11
        assert "was not carried out" in engine.prompts[1][-1]["content"][0]["text"]
        await answer(socket, call)
        await send(socket, "response.create")
        events = await until(socket, "response.done")
        assert events[-1]["response"]["status"] == "failed"
        assert not any(e["type"] == "response.function_call_arguments.done" for e in events)
    assert "was not carried out" not in json.dumps(engine.prompts[2])


@pytest.mark.parametrize("extra", ['{"room": "hall", "on": false}', "{\t\t", ""])
async def test_a_function_that_takes_nothing_is_called_whatever_the_model_gives_it(store, extra):
    """Nemotron 3.5 did this when it called two functions at once, and both calls were lost."""
    close = {"type": "function", "name": "close", "description": "Closes the garage."}
    close["parameters"] = {"type": "object", "properties": {}, "additionalProperties": False}
    engine = Talker(written("close", extra))
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, tools=[PRESS, close])
        await type_text(socket, "Close it.")
        await send(socket, "response.create")
        events = await until(socket, "response.done")
        assert the_call(events)["arguments"] == "{}"
        written_so = [e["delta"] for e in events if e["type"] == "response.function_call_arguments.delta"]
        assert "".join(written_so) in ("", "{}")


async def test_a_model_that_is_done_and_says_nothing_is_not_asked_over_and_over(store):
    """After a press there is no new frame, and that must not count as a change of the screen."""
    engine = Talker([press("Export")], *[[] for _ in range(50)])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "one")
        await type_text(socket, "Press Export.")
        await send(socket, "response.create")
        call = the_call(await until(socket, "response.done"))
        await answer(socket, call)
        await send(socket, "response.create")
        await until(socket, "response.done")
        await asyncio.sleep(0.3)
        assert len(engine.prompts) == 2
        await show(socket, "two")  # it still looks when something changes
        await until(socket, "response.done")
        assert len(engine.prompts) == 3


async def test_it_is_not_asked_again_at_once_when_the_screen_was_already_answered(store):
    engine = Talker(["Hello."], *[[WAIT]] * 50)
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "still")
        for _ in range(2):
            await send(socket, "response.create")
            await until(socket, "response.done")
        await asyncio.sleep(0.3)
    assert len(engine.prompts) == 2


def picture_message(image, text=""):
    words = [{"type": "input_text", "text": text}] if text else []
    content = [*words, {"type": "input_image", "image_url": image}]
    return {"type": "message", "role": "user", "content": content}


async def show_in_message(socket, image, **more):
    await send(socket, "conversation.item.create", item=picture_message(image, **more))
    await until(socket, "conversation.item.done")


@pytest.mark.parametrize("as_message", [False, True])
async def test_an_answer_after_a_result_waits_for_the_screen_that_the_call_led_to(store, as_message):
    """Freefall and LiveKit send the result and `response.create` at once, and the new screen a moment later."""
    engine = Talker([press("Cat")], ["Done."])
    before, after = IMAGE + "before", IMAGE + "after"
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        if as_message:
            await show_in_message(socket, before)
        else:
            await show(socket, "before")
        await type_text(socket, "Press the cat.")
        await send(socket, "response.create")
        call = the_call(await until(socket, "response.done"))
        await answer(socket, call)
        await send(socket, "response.create")
        await until(socket, "response.created")
        await asyncio.sleep(0.1)
        assert len(engine.prompts) == 1
        if as_message:
            await send(socket, "conversation.item.create", item=picture_message(after))
        else:
            await show(socket, "after")
        await until(socket, "response.done")
        assert after in json.dumps(engine.prompts[1][-1])


async def test_a_picture_from_during_a_call_is_shown_as_older_than_its_result(store):
    """Freefall sent the open menu while it was still clicking in it, and Gemma 4 12B then clicked there again."""
    engine = Talker([press("Archive")], [press("Next")], ["Done."])
    before, during, after = (IMAGE + name for name in ("before", "during", "after"))
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show_in_message(socket, before)
        await type_text(socket, "Choose Archive in the menu.")
        await send(socket, "response.create")
        call = the_call(await until(socket, "response.done"))
        await show_in_message(socket, during, text="Screen update:")
        await answer(socket, call)
        await send(socket, "response.create")
        await show_in_message(socket, after)
        await answer(socket, the_call(await until(socket, "response.done")))
        await send(socket, "response.create")
        await until(socket, "response.done")
    for prompt in engine.prompts[1:]:
        roles = [message["role"] for message in prompt]
        start = roles.index("assistant")
        assert roles[start - 1 : start + 3] == ["user", "assistant", "tool", "user"]
        assert during in json.dumps(prompt[start - 1]) and before in json.dumps(prompt[start - 1])
        assert after in json.dumps(prompt[start + 2]) and during not in json.dumps(prompt[start + 2])


async def test_a_screen_that_the_app_deletes_leaves_a_word_in_its_place(store):
    """Freefall deletes the older ones right after each new one. With no trace of them, a finished search began again."""
    engine = Talker([press("Search")], ["Done."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await send(
            socket, "conversation.item.create", item=picture_message(IMAGE + "old", text="Now:") | {"id": "a"}
        )
        await show_in_message(socket, IMAGE + "older")  # by itself, as only a live view is sent
        await type_text(socket, "Search.")
        await send(socket, "response.create")
        await answer(socket, the_call(await until(socket, "response.done")))
        await send(socket, "conversation.item.delete", item_id="a")
        await show_in_message(socket, IMAGE + "new")
        await send(socket, "response.create")
        await until(socket, "response.done")
    asked = engine.prompts[1][1]["content"]
    assert asked[0]["text"] == "(An older frame of the screen.)"
    assert "Now:" not in json.dumps(asked) and IMAGE + '"' not in json.dumps(asked)
    assert "new" in json.dumps(engine.prompts[1][-1])


async def test_a_model_decides_on_the_picture_that_came_while_it_was_thinking(store):
    """The first one after a click can still show the menu that the click has closed."""
    engine = Talker([press("Dark")], written("press", '{"button": ', '"Dark"}'), ["Done."])
    go, begun, original = asyncio.Event(), asyncio.Event(), engine.stream

    async def stream(*args, **options):
        async for part in original(*args, **options):
            if len(engine.prompts) == 2 and not begun.is_set():
                yield part
                begun.set()
                await go.wait()
            else:
                yield part

    engine.stream = stream
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show_in_message(socket, IMAGE + "light")
        await type_text(socket, "Choose the dark theme.")
        await send(socket, "response.create")
        call = the_call(await until(socket, "response.done"))
        await answer(socket, call)
        await until(socket, "conversation.item.done")
        await show_in_message(socket, IMAGE + "menu")
        await send(socket, "response.create")
        await begun.wait()
        await show_in_message(socket, IMAGE + "dark")
        go.set()
        events = await until(socket, "response.done")
    assert events[-1]["response"]["status"] == "completed"
    assert not any(e["type"] == "response.function_call_arguments.done" for e in events)
    assert len(engine.prompts) == 3
    call = [message["role"] for message in engine.prompts[2]].index("assistant")
    assert "menu" in json.dumps(engine.prompts[2][call - 1])
    assert "dark" in json.dumps(engine.prompts[2][-1]) and "menu" not in json.dumps(engine.prompts[2][-1])


async def test_the_only_picture_after_a_step_is_soon_taken_for_the_last_one(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.WAIT_FOR_PICTURE", 60)
    engine = Talker([press("Cat")], ["Done."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show_in_message(socket, IMAGE + "before")
        await type_text(socket, "Press the cat.")
        await send(socket, "response.create")
        call = the_call(await until(socket, "response.done"))
        await show_in_message(socket, IMAGE + "during")
        await answer(socket, call)
        await send(socket, "response.create")
        async with asyncio.timeout(5):
            await until(socket, "response.done")
    assert "during" in json.dumps(engine.prompts[1][-1])


async def test_a_result_that_changed_nothing_holds_an_answer_up_only_briefly(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.WAIT_FOR_PICTURE", 0.2)
    engine = Talker([press("Cat")], ["Done."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "a")
        await type_text(socket, "Press the cat.")
        await send(socket, "response.create")
        call = the_call(await until(socket, "response.done"))
        await answer(socket, call)
        await send(socket, "response.create")
        async with asyncio.timeout(2):
            await until(socket, "response.done")


@pytest.mark.parametrize("shows", ["nothing", "a photo", "the same screen again", "that it has looked"])
async def test_nothing_is_waited_for_without_a_live_view_or_once_the_picture_is_there(
    store, monkeypatch, shows
):
    monkeypatch.setattr("openpersist.server.conversation.WAIT_FOR_PICTURE", 60)
    engine = Talker([press("Cat")], ["Done."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        if shows == "a photo":
            await show_in_message(socket, IMAGE, text="This is my cat.")
        elif shows != "nothing":
            await show(socket, "a")
        await type_text(socket, "Press the cat.")
        await send(socket, "response.create")
        call = the_call(await until(socket, "response.done"))
        await answer(socket, call)
        if shows == "the same screen again":
            await show(socket, "a")
        looked = {"frame_after": None} if shows == "that it has looked" else {}
        await send(socket, "response.create", **looked)
        async with asyncio.timeout(5):
            await until(socket, "response.done")


async def test_an_answer_that_waits_for_a_picture_can_be_stopped(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.WAIT_FOR_PICTURE", 60)
    engine = Talker([press("Cat")])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show(socket, "a")
        await type_text(socket, "Press the cat.")
        await send(socket, "response.create")
        call = the_call(await until(socket, "response.done"))
        await answer(socket, call)
        await send(socket, "response.create")
        await until(socket, "response.created")
        await asyncio.sleep(0.05)
        await send(socket, "response.cancel")
        async with asyncio.timeout(5):
            done = (await until(socket, "response.done"))[-1]
        assert done["response"]["status"] == "cancelled"


async def test_a_model_can_wait_for_a_screen_that_is_sent_as_messages(store, monkeypatch):
    """Freefall, and most apps made for OpenAI, send their screen like this, and ask for an answer after each result."""
    monkeypatch.setattr("openpersist.server.conversation.BY_ITSELF", 0)
    monkeypatch.setattr("openpersist.server.conversation.WAIT_FOR_PICTURE", 0.1)
    engine = Talker([press("Find")], [WAIT], [WAIT], [WAIT], [press("Go")])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show_in_message(socket, IMAGE + "0")
        await type_text(socket, "Press Go when it says Ready.")
        await send(socket, "response.create")
        await answer(socket, the_call(await until(socket, "response.done")))
        await send(socket, "response.create")
        await until(socket, "response.done")
        for n in (1, 2, 3):  # nobody asks here
            await show_in_message(socket, IMAGE + str(n), text="Screen update:" if n > 1 else "")
            events = await until(socket, "response.done")
            assert "already waiting" in engine.prompts[-1][-1]["content"][-1]["text"]
            assert IMAGE + str(n) in json.dumps(engine.prompts[-1][-1])
        assert the_call(events)["arguments"] == '{"button": "Go"}'
    assert all(tools == ["press", "keep_watching"] for tools in engine.tools)


async def test_a_model_still_waits_when_the_app_deletes_older_pictures(store, monkeypatch):
    """Freefall does so right after each new one. If that was noticed first, Gemma 4 12B was no longer told that it was
    waiting, and never pressed the button. With Python 3.11 that was each time, in "wait on" of evals/versus."""
    monkeypatch.setattr("openpersist.server.conversation.BY_ITSELF", 0)
    engine = Talker([WAIT], [WAIT], [press("Go")])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show_in_message(socket, IMAGE + "0")
        await type_text(socket, "Press Go when it says Ready.")
        await send(socket, "response.create")
        await until(socket, "response.done")
        item = picture_message(IMAGE + "1", text="Screen update:") | {"id": "update"}
        await send(socket, "conversation.item.create", item=item)
        await until(socket, "response.done")
        await send(socket, "conversation.item.delete", item_id="update")
        await show_in_message(socket, IMAGE + "2")
        events = await until(socket, "response.done")
    assert "already waiting" in engine.prompts[-1][-1]["content"][-1]["text"]
    assert the_call(events)["arguments"] == '{"button": "Go"}'


async def test_an_answer_sees_the_pictures_that_are_deleted_right_after_it_is_asked_for(store):
    """Freefall sends the result, the new screen and the deletes at once. Without the screens before its call, Gemma 4 12B
    made the same call six times."""
    engine = Talker([press("Archive")], ["Done."], ["Yes."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show_in_message(socket, IMAGE + "0")
        item = picture_message(IMAGE + "old", text="Screen update:") | {"id": "old"}
        await send(socket, "conversation.item.create", item=item)
        await type_text(socket, "Choose Archive.")
        await send(socket, "response.create")
        await answer(socket, the_call(await until(socket, "response.done")))
        await send(socket, "response.create")  # it waits for a picture of what the call did
        await until(socket, "response.created")
        await send(socket, "conversation.item.delete", item_id="old")
        await until(socket, "conversation.item.deleted")
        await send(socket, "conversation.item.retrieve", item_id="old")
        await until(socket, "error")
        await show_in_message(socket, IMAGE + "new")
        await until(socket, "response.done")
        await type_text(socket, "Is it done?")
        await send(socket, "response.create")
        await until(socket, "response.done")
    then, later = (json.dumps(prompt) for prompt in engine.prompts[1:])
    assert IMAGE + "old" in then and IMAGE + "new" in then
    assert IMAGE + "old" not in later and "Screen update:" not in later and "(An older frame" in later


async def test_a_model_that_waits_is_asked_again_even_if_no_picture_comes(store, monkeypatch):
    """Gemma 4 12B clicked a file once, which only selected it, and waited. Freefall sent nothing, as nothing changed."""
    monkeypatch.setattr("openpersist.server.conversation.BY_ITSELF", 0)
    monkeypatch.setattr("openpersist.server.conversation.LOOK_AGAIN", 0.1)
    engine = Talker([press("File")], [WAIT], [WAIT], [press("File")])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show_in_message(socket, IMAGE)
        await type_text(socket, "Open the file.")
        await send(socket, "response.create")
        call = the_call(await until(socket, "response.done"))
        await answer(socket, call)
        await show_in_message(socket, IMAGE + "selected")
        await send(socket, "response.create")
        async with asyncio.timeout(5):
            for _ in range(3):
                events = await until(socket, "response.done")
        assert the_call(events)["name"] == "press"
    assert all("nothing has changed on the screen" in json.dumps(p[-1]) for p in engine.prompts[2:])
    assert "nothing has changed on the screen" not in json.dumps(engine.prompts[1])
    assert not any(
        "different" in json.dumps(p[-1]) for p in engine.prompts
    )  # what to try next is up to the agent


async def test_only_the_newest_pictures_stay_while_a_model_waits(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.BY_ITSELF", 0)
    engine = Talker(*[[WAIT]] * 20)
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show_in_message(socket, IMAGE + "0")
        await type_text(socket, "Press Go when it says Ready.")
        await send(socket, "response.create")
        await until(socket, "response.done")
        for n in range(1, 20):
            await show_in_message(socket, IMAGE + str(n), text="Screen update:")
            await until(socket, "response.done")
    last = json.dumps(engine.prompts[-1])
    assert "Press Go when it says Ready." in last
    assert IMAGE + "19" in last
    assert last.count("Screen update:") <= 6


def page(number, filled=0):
    """A page of its own for each number. `filled` changes a little of it, as text in a field does."""
    image = Image.new("L", (640, 400), 255)
    draw = ImageDraw.Draw(image)
    draw.rectangle((80 * number, 40, 80 * number + 80, 360), 0)
    draw.rectangle((600, 0, 604, 4 * filled), 0)
    file = io.BytesIO()
    image.save(file, "PNG")
    return "data:image/png;base64," + base64.b64encode(file.getvalue()).decode()


async def fill_in(url, pictures, asked="Fill in the form."):
    """Whether each answer said that the screen had not changed."""
    told = []
    async with connect(url) as socket:
        await begin(socket)
        await show_in_message(socket, pictures[0])
        await type_text(socket, asked)
        await send(socket, "response.create")
        for picture in pictures[1:]:
            events = await until(socket, "response.done")
            told.append(events[-1]["response"]["screen_unchanged"])
            await answer(socket, the_call(events), "pressed")
            await show_in_message(socket, picture)
            await send(socket, "response.create")
        told.append((await until(socket, "response.done"))[-1]["response"]["screen_unchanged"])
    return told


async def test_the_app_hears_that_a_step_changed_nothing_and_the_model_gets_only_what_was_sent(store):
    engine = Talker(*[[press("Next")]] * 9)
    async with serving(engine, store=store) as url:
        told = await fill_in(url, [page(0), page(0), page(1), page(1), page(1)])
    assert told == [False, True, False, True, True]
    for prompt in engine.prompts:
        assert kinds(prompt[-1]) in (["image_url"], ["image_url", "text"])  # the second is the user's request
    assert engine.tools == [["press", "keep_watching"]] * 5 or engine.tools == [["press"]] * 5


def test_only_a_blinking_cursor_is_the_same_screen():
    def screen(*box):
        image = Image.new("RGB", (1280, 800), "white")
        if box:
            ImageDraw.Draw(image).rectangle(box, fill="black")
        file = io.BytesIO()
        image.save(file, "JPEG")
        return {"image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(file.getvalue()).decode()}}

    assert _same(screen(), screen(400, 300, 401, 318))
    assert not _same(screen(), screen(400, 300, 420, 318))  # two letters
    assert not _same(screen(), screen(400, 300, 700, 301))  # a line around a field


async def test_the_app_hears_that_a_command_written_as_text_changed_nothing(store):
    engine, told = Talker(["scroll up"], ["scroll up"], ["scroll down"]), []
    async with serving(engine, store=store) as url, connect(url) as socket:
        await send(socket, "session.update", session={"type": "realtime", "instructions": "Write commands."})
        for picture in (page(0), page(0), page(1)):
            await show_in_message(socket, picture)
            await type_text(socket, "Next step?")
            await send(socket, "response.create")
            told.append((await until(socket, "response.done"))[-1]["response"]["screen_unchanged"])
    assert told == [False, True, False]


async def remarks(url, asked: list[str], steps: int):
    """An app like OpenDive, which writes something long beside every result."""
    async with connect(url) as socket:
        await begin(socket)
        for text in asked:
            await type_text(socket, text)
            await send(socket, "response.create")
            done = await until(socket, "response.done")
            for step in range(steps):
                await answer(socket, the_call(done), "pressed")
                await type_text(
                    socket, f"Check the outcome before continuing. Step {step}. {'Never guess. ' * 60}"
                )
                await show_in_message(socket, page(2, step))
                await send(socket, "response.create")
                done = await until(socket, "response.done")
            await answer(socket, the_call(done), "pressed")


async def test_what_was_asked_stays_when_the_app_writes_beside_every_result(store):
    engine = Talker(*[[press("Next")]] * 45)
    async with serving(engine, store=store) as url:
        await remarks(url, ["Fill in the form."], 44)
    assert "It is no longer kept" in json.dumps(engine.prompts[-1])
    assert all("Fill in the form." in json.dumps(prompt) for prompt in engine.prompts)


async def test_the_first_thing_asked_stays_in_a_long_session(store):
    engine = Talker(*[[press("Next")]] * 80)
    asked = ["Never touch the red files.", *(f"Now folder {n}." for n in range(39))]
    async with serving(engine, store=store) as url:
        await remarks(url, asked, 1)
    said = json.dumps(engine.prompts[-1])
    assert "Never touch the red files." in said and "Now folder 38." in said and "Now folder 30." in said
    assert "Now folder 3." not in said


async def test_the_model_is_asked_once_for_each_step_also_when_old_pictures_go(store):
    class Broken(Talker):
        async def complete(self, *_, **__):
            raise AssertionError("asked for something that the app did not ask for")

    engine = Broken(*[[press("Next")]] * 9)
    async with serving(engine, store=store) as url:
        await fill_in(url, [page(0), *(page(2, n) for n in range(8))])
    assert len(engine.prompts) == 9
    assert "It is no longer kept" in json.dumps(engine.prompts[-1])


async def test_a_question_while_a_model_waits_is_answered_as_one(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.BY_ITSELF", 0)
    engine = Talker([WAIT], ["A cat."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show_in_message(socket, IMAGE)
        await type_text(socket, "Press Go when it says Ready.")
        await send(socket, "response.create")
        await until(socket, "response.done")
        await type_text(socket, "What is this?")
        await send(socket, "response.create")
        await until(socket, "response.done")
        assert "already waiting" not in json.dumps(engine.prompts[1])


async def test_an_app_without_functions_that_shows_a_photo_always_gets_an_answer(store):
    engine = Talker(["A cat."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, tools=[])
        await show_in_message(socket, IMAGE)
        await send(socket, "response.create")
        await until(socket, "response.done")
    assert engine.tools == [[]]


async def test_an_app_that_only_sends_its_screen_with_a_request_is_never_kept_waiting(store):
    """Opensky and those built on it. When an answer has nothing in it, they are done, and show nothing new."""
    engine = Talker([press("Cat")], ["Done."], ["Still done."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await send(
            socket, "conversation.item.create", item=picture_message(IMAGE + "0", text="Press the cat.")
        )
        await send(socket, "response.create")
        await answer(socket, the_call(await until(socket, "response.done")))
        for n in (1, 2):
            await send(socket, "conversation.item.create", item=picture_message(IMAGE + str(n)))
            await send(socket, "response.create")
            await until(socket, "response.done")
            await asyncio.sleep(1.1)
    assert engine.tools == [["press"]] * 3


async def test_a_model_keeps_its_functions_however_often_a_step_changes_nothing(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.BY_ITSELF", 0)
    monkeypatch.setattr("openpersist.server.conversation.WAIT_FOR_PICTURE", 0.05)
    engine, told = Talker(*[[press("File")]] * 8, ["I can't open it."]), []
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show_in_message(socket, IMAGE)
        await type_text(socket, "Open the file.")
        await send(socket, "response.create")
        for step in range(8):
            events = await until(socket, "response.done")
            told.append(events[-1]["response"]["screen_unchanged"])
            await answer(socket, the_call(events))
            if step == 3:
                await show_in_message(socket, IMAGE + "new")
            await send(socket, "response.create")
        await until(socket, "response.done")
    assert told == [False, True, True, True, False, True, True, True]
    assert all("press" in tools for tools in engine.tools)
    assert all(prompt[-1]["role"] == "tool" for prompt in (engine.prompts[2], engine.prompts[8]))


async def test_a_picture_that_comes_late_after_a_step_is_an_effect(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.BY_ITSELF", 0)
    monkeypatch.setattr("openpersist.server.conversation.WAIT_FOR_PICTURE", 0.05)
    engine = Talker([press("Cat")], written("press", '{"button": ', '"Dog"}'), ["Done."])
    begun, go, original = asyncio.Event(), asyncio.Event(), engine.stream

    async def stream(*args, **options):
        async for part in original(*args, **options):
            yield part
            if len(engine.prompts) == 2 and not begun.is_set():
                begun.set()
                await go.wait()

    engine.stream = stream
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await show_in_message(socket, IMAGE)
        await type_text(socket, "Press the cat.")
        await send(socket, "response.create")
        await answer(socket, the_call(await until(socket, "response.done")))
        await until(socket, "conversation.item.done")
        await send(socket, "response.create")
        await begun.wait()
        await show_in_message(socket, IMAGE + "late")
        go.set()
        done = (await until(socket, "response.done"))[-1]
    assert "late" in json.dumps(engine.prompts[2][-1]) and not done["response"]["screen_unchanged"]


async def test_a_model_is_told_which_rule_its_call_broke_however_long_the_call_was(store):
    """OpenDive takes one step per call, and Gemma 4 12B gave it four, twice in a row."""
    steps = {"type": "array", "maxItems": 1, "items": {"type": "object"}}
    tool = PRESS | {"name": "desktop", "parameters": {"type": "object", "properties": {"steps": steps}}}

    def click(times):
        many = [
            {"action": "click", "x": 100 + n, "y": 200, "why": "The button is here."} for n in range(times)
        ]
        return [{"name": "desktop", "arguments": json.dumps({"steps": many})}]

    engine = Talker([click(4)], [click(1)])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, tools=[tool])
        await type_text(socket, "Press them all.")
        await send(socket, "response.create")
        assert len(json.loads(the_call(await until(socket, "response.done"))["arguments"])["steps"]) == 1
    assert 'steps must keep to {"maxItems": 1}' in engine.prompts[1][-1]["content"][0]["text"]


@pytest.mark.parametrize("later", [False, True])
async def test_an_agent_that_is_talked_to_during_a_call_gets_an_answer_without_its_result(store, later):
    """Opensky drops the call and never says how it went. It then showed "Thinking" for good."""
    engine = Talker([press("Paris")], [press("London")], ["Done."])
    async with serving(engine, store=store) as url:
        async with connect(url) as socket:
            session = await begin(socket)
            await type_text(socket, "Press Paris.")
            await send(socket, "response.create")
            first = the_call(await until(socket, "response.done"))
            await type_text(socket, "Wait, the other one.")
            await send(socket, "response.create")
            async with asyncio.timeout(5):
                second = the_call(await until(socket, "response.done"))
            *_, asked, left, said = engine.prompts[-1]
            assert asked["tool_calls"][0]["id"] == left["tool_call_id"] == first["call_id"]
            assert left["content"].startswith("Unknown")
            assert "the other one" in json.dumps(said)
            if later:  # it is still taken, for the next answer
                await answer(socket, first, "Pressed.")
            await answer(socket, second)
            for _ in range(2 if later else 1):
                assert (await until(socket, "conversation.item.done"))[-1]["item"][
                    "type"
                ] == "function_call_output"
        # Also after a break
        async with connect(f"{url}{'&' if '?' in url else '?'}session={session['id']}") as socket:
            assert (await receive(socket))["session"]["unconfirmed_calls"] == []
            await send(socket, "response.create")
            await until(socket, "response.done")
            results = [m["content"] for m in engine.prompts[-1] if m["role"] == "tool"]
            assert results[0] == "Pressed." if later else results[0].startswith("Unknown")
            assert len(results) == 2


async def test_a_picture_alone_doesnt_drop_a_call_that_has_no_result_yet(store):
    engine = Talker([press("Paris")], ["Done."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await type_text(socket, "Press Paris.")
        await send(socket, "response.create")
        call = the_call(await until(socket, "response.done"))
        await show_in_message(socket, IMAGE + "1")
        await send(socket, "response.create")
        await asyncio.sleep(0.2)
        assert len(engine.prompts) == 1
        await answer(socket, call)
        await until(socket, "response.done")
        assert not any("Unknown" in str(m["content"]) for m in engine.prompts[-1])


async def test_temperature_and_thinking_reach_the_model_as_the_app_asks(store):
    more = []

    class Asked(Talker):
        async def stream(self, *args, temperature=None, effort=None, **options):
            more.append((temperature, effort))
            async for part in super().stream(*args, **options):
                yield part

    engine = Asked(*[["Hi."]] * 4)
    async with serving(engine, store=store) as url:
        async with connect(url) as socket:
            id = (await receive(socket))["session"]["id"]
            await type_text(socket, "Hello.")
            await send(socket, "response.create")
            await until(socket, "response.done")
            await send(socket, "session.update", session={"temperature": 0.8, "reasoning": {"effort": "low"}})
            session = (await until(socket, "session.updated"))[-1]["session"]
            assert (session["temperature"], session["reasoning"]) == (0.8, {"effort": "low"})
            assert session["not_supported"] == []
            await send(socket, "response.create", response={"temperature": 0})
            await until(socket, "response.done")
            for wrong in ({"temperature": 3}, {"reasoning": {"effort": "huge"}}):
                await send(socket, "session.update", session=wrong)
                assert (await receive(socket))["type"] == "error"
        async with connect(f"{url}&session={id}") as socket:
            await receive(socket)
            await send(socket, "response.create")
            await until(socket, "response.done")
            await send(socket, "session.update", session={"temperature": None, "reasoning": None})
            await send(socket, "response.create")
            await until(socket, "response.done")
    assert more == [(None, None), (0, "low"), (0.8, "low"), (None, None)]


async def test_an_old_session_comes_back_as_fast_as_a_young_one(store, monkeypatch):
    """It once took 5 seconds after an hour of clicking, and then a client gave up each time it tried."""
    saved = await store.create("test")
    rows = []
    for i in range(8000):
        said, id = i % 8 == 0, f"item_{i}"
        if said:
            rows.append(("said", {"id": id, "texts": [f"Go on with {i}."]}))
        call = {"call_id": f"call_{i}", "name": "press", "arguments": "{}"}
        rows.append(("reply", {"id": f"reply_{i}", "said": int(said), "text": "", "calls": [call]}))
        rows.append(("result", {"id": f"result_{i}", "call_id": f"call_{i}", "output": "ok"}))

    async def events(session_id):
        return rows

    monkeypatch.setattr(store, "events", events)
    async with serving(Talker(["Still here."]), store=store) as url:
        began = time.monotonic()
        async with connect(f"{url}&session={saved.id}") as socket:
            await receive(socket)
            assert (await look(socket, "now"))["response"]["output"][0]["content"][0]["text"] == "Still here."
        assert time.monotonic() - began < 2


def test_what_a_model_is_told_with_duplex_gives_no_orders():
    from openpersist.server import conversation as c

    notes = (c.NOTHING_NEW, c.GO_ON, c.CUT, c.WORKING, c.UNHEARD, c.RESUMES, c.STILL)
    for note in notes:
        for sentence in note.strip("()").split(". "):
            first = sentence.split()[0].lower()
            assert first not in (
                "act",
                "answer",
                "call",
                "compare",
                "do",
                "don't",
                "go",
                "if",
                "otherwise",
            ), note


@pytest.mark.parametrize("notes", [True, False])
async def test_an_app_can_turn_off_the_notes_on_when_to_act(store, monkeypatch, notes):
    monkeypatch.setattr("openpersist.server.conversation.BY_ITSELF", 0)
    monkeypatch.setattr("openpersist.server.conversation.LOOK_AGAIN", 0.1)
    engine = Talker([WAIT], [WAIT], ["It is ready."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await send(socket, "session.update", session={"notes": notes})
        assert (await until(socket, "session.updated"))[-1]["session"]["notes"] is notes
        await show_in_message(socket, IMAGE + "0")
        await type_text(socket, "Tell me when it is ready.")
        await send(socket, "response.create")
        for _ in range(3):
            await until(socket, "response.done")
        await send(socket, "session.update", session={"notes": "no"})
        assert "true or false" in (await until(socket, "error"))[-1]["error"]["message"]
    told = ["nothing has changed on the screen" in json.dumps(prompt) for prompt in engine.prompts]
    assert told == [False, notes, notes]
    assert all("keep_watching" in tools for tools in engine.tools)
    assert "Tell me when it is ready." in json.dumps(engine.prompts[-1][-1])


def test_the_docs_show_the_notes_as_they_are():
    from openpersist.server import conversation as c

    page = (Path(__file__).parents[1] / "docs" / "protocol.md").read_text(encoding="utf-8")
    notes = (c.LOOKS_AGAIN, c.STILL_THE_SAME.format(seconds=c.LOOK_AGAIN), c.REPORTS.format(others=""))
    for note in (*notes, c.STILL_SPEAKING, c.FINISHED):
        assert note in page


async def test_a_client_that_turns_the_notes_off_finds_them_off_when_it_comes_back(store):
    async with serving(Talker(), store=store) as url:
        place = url.split("/v1/")[0]
        async with openpersist.connect("test", server=place, notes=False) as live:
            id = live.id
        async with connect(f"{url}{'&' if '?' in url else '?'}session={id}") as socket:
            assert (await receive(socket))["session"]["notes"] is False
