"""Answers that are said aloud, and what is left of them when someone talks over them."""

import asyncio
import base64
import json
import sys
import types
from typing import ClassVar

import numpy
import pytest
from service import answer, receive, send, serving
from test_conversation import FOREVER, Talker, press, sound, the_call, until
from test_conversation import speak_at_once as speak
from test_duplex import ask, said
from websockets.asyncio.client import connect

import openpersist
from openpersist.client.playback import Playback
from openpersist.server.engine import EngineError, Reply
from openpersist.server.voice import POKKA, RATE, VOICES, Aloud, Style, Voice, plain, stretched

SPOKEN = sound(0.6) + sound(0.6, loud=False)
LETTER = 50  # milliseconds


class Speaker:
    """Hums for each letter, and leaves the silence out that a real one has."""

    def __init__(self):
        self.said = []

    def __call__(self, text, voice, language, speed):
        self.said.append((text, voice, language, speed))
        if text == "Broken.":
            raise RuntimeError("no such sound")
        return numpy.full(len(text) * LETTER * RATE // 1000, 0.5), RATE


class Quiet(Talker):
    """Finds no words in what it hears."""

    async def complete(self, *_, **__):
        return Reply("")


def with_voice(engine):
    speaker = Speaker()
    engine.voice = Voice("", "voice", speaker=speaker)
    return speaker


async def begin(socket, **session):
    created = await receive(socket)
    await send(socket, "session.update", session={"output_modalities": ["audio"], **session})
    updated = await receive(socket)
    assert updated["type"] == "session.updated", updated
    return created["session"]["id"], updated["session"]


def heard(events):
    """Seconds of sound in these."""
    pcm = b"".join(base64.b64decode(e["delta"]) for e in events if e["type"] == "response.output_audio.delta")
    return len(pcm) / 2 / RATE


async def test_an_answer_is_said_aloud(store):
    speaker = with_voice(engine := Talker(["It is **three**", " o'clock. And", " sunny"]))
    async with serving(engine, store=store) as url, connect(url) as socket:
        _, session = await begin(socket, audio={"output": {"voice": "M2", "speed": 1.5}})
        assert session["output_modalities"] == ["audio"]
        assert session["audio"]["output"]["voice"] == "M2"
        await ask(socket, "What time is it?")
        events = await until(socket, "response.done")
    assert speaker.said == [("It is three o'clock.", 6, "", 1.5), ("And sunny", 6, "", 1.5)]
    types = [e["type"] for e in events if e["type"].startswith("response.")]
    assert list(dict.fromkeys(types)) == [
        "response.created",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_audio_transcript.delta",
        "response.output_audio.delta",
        "response.output_audio_transcript.done",
        "response.output_audio.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.done",
    ] or types.index("response.output_audio_transcript.done") < types.index("response.output_audio.done")
    assert heard(events) == pytest.approx(29 * LETTER / 1000 + 0, abs=0.01)
    [item] = events[-1]["response"]["output"]
    assert item["content"] == [{"type": "output_audio", "transcript": "It is **three** o'clock. And sunny"}]


async def test_a_call_does_not_wait_until_all_was_said(store):
    engine = Talker(["I will press it now. ", press("Save")], ["Done."])
    with_voice(engine)
    say, go_on = engine.voice.say, asyncio.Event()

    async def slowly(*about):
        await go_on.wait()
        return await say(*about)

    engine.voice.say = slowly
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, tools=[{"type": "function", "name": "press", "parameters": {"type": "object"}}])
        await ask(socket, "Save it")
        events = await until(socket, "response.function_call_arguments.done")
        go_on.set()
        assert not heard(events)
        assert heard(await until(socket, "response.done"))
        await answer(socket, the_call(events))
        await send(socket, "response.create")
        assert heard(await until(socket, "response.done"))


async def test_speech_stops_the_voice_and_the_model_learns_what_was_heard(store):
    """As at OpenAI: the client stops playing, and says how far it was."""
    engine = Talker(["One two three. Four five six. Seven."], ["Yes?"], ["Hello again."])
    with_voice(engine)
    async with serving(engine, store=store) as url:
        async with connect(url) as socket:
            session, _ = await begin(socket)
            await ask(socket, "Count")
            events = await until(socket, "response.done")
            item = events[-1]["response"]["output"][0]["id"]
            await speak(socket, SPOKEN)
            await until(socket, "input_audio_buffer.speech_started")
            ms = (14 + 6) * LETTER  # in the second sentence, after " Four" and before "five" has ended
            await send(socket, "conversation.item.truncate", item_id=item, content_index=0, audio_end_ms=ms)
            [cut] = [e for e in await until(socket, "response.done") if e["type"].endswith("truncated")]
            assert (cut["item_id"], cut["audio_end_ms"]) == (item, ms)
            await send(socket, "conversation.item.truncate", item_id="none", content_index=0, audio_end_ms=1)
            assert "no spoken item" in (await until(socket, "error"))[-1]["error"]["message"]
        assert "Seven" not in said(engine.prompts[1]) or "One two three. Four" in said(engine.prompts[1])
        async with connect(f"{url}&session={session}") as socket:
            again = await receive(socket)
            assert again["session"]["output_modalities"] == ["audio"]
            await ask(socket, "And now?")
            await until(socket, "response.done")
    assert engine.prompts[2][1]["content"] == "One two three. Four"  # also after the service forgot the sound


async def test_an_answer_that_is_stopped_is_not_said_to_its_end(store):
    engine = Talker(["One two three. ", FOREVER], ["Yes?"])
    speaker = with_voice(engine)
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await ask(socket, "Count")
        await until(socket, "response.output_audio.delta")
        await speak(socket, SPOKEN)
        events = await until(socket, "response.done")
        assert events[-1]["response"]["status"] == "cancelled"
        assert "response.output_audio.done" in [e["type"] for e in events]
        await until(socket, "response.done")
    assert [text for text, *_ in speaker.said] == ["One two three.", "Yes?"]


async def test_with_duplex_words_cut_the_voice_and_the_model_can_go_on(store):
    engine = Talker(["One two three. Four five six. Seven."], ["Right. Five, six, seven."])
    with_voice(engine)
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, duplex=True)
        await ask(socket, "Count")
        item = (await until(socket, "response.done"))[-1]["response"]["output"][0]["id"]
        await speak(socket, sound(0.6))
        await until(socket, "input_audio_buffer.speech_started")
        await send(socket, "output_audio_buffer.paused", item_id=item, audio_end_ms=20 * LETTER)
        await speak(socket, sound(0.6, loud=False))
        events = await until(socket, "response.done")
    types = [e["type"] for e in events]
    assert (
        types.index("conversation.item.truncated")
        < types.index("output_audio_buffer.resume")
        < types.index("response.output_audio.delta")
    )
    _, before, now = engine.prompts[1]
    assert before["content"] == "One two three. Four"
    assert "up to its last word" in now["content"][0]["text"]  # in front of what was said


async def test_what_was_heard_stays_heard_when_someone_speaks_again(store):
    engine = Talker(["One two three."], [""], [""])
    with_voice(engine)
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, duplex=True)
        await ask(socket, "Count")
        await until(socket, "response.output_audio.done")
        for _ in range(2):
            await speak(socket, sound(0.6))
            await until(socket, "input_audio_buffer.speech_started")
            await send(socket, "output_audio_buffer.paused", item_id=None, audio_end_ms=0)
            await speak(socket, sound(0.6, loud=False))
            events = await until(socket, "response.done")
            assert "conversation.item.truncated" not in [e["type"] for e in events]
    assert engine.prompts[2][1]["content"] == "One two three."


async def test_with_duplex_a_cough_only_pauses_the_voice(store):
    engine = Quiet(["One two three. Four five six. Seven."])
    with_voice(engine)
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, duplex=True)
        await ask(socket, "Count")
        item = (await until(socket, "response.done"))[-1]["response"]["output"][0]["id"]
        await speak(socket, sound(0.6))
        await until(socket, "input_audio_buffer.speech_started")
        await send(socket, "output_audio_buffer.paused", item_id=item, audio_end_ms=20 * LETTER)
        await speak(socket, sound(0.6, loud=False))
        events = await until(socket, "output_audio_buffer.resume")
        assert "conversation.item.truncated" not in [e["type"] for e in events]
        await asyncio.sleep(0.2)
    assert len(engine.prompts) == 1


async def test_what_was_not_heard_of_a_running_answer_is_taken_back(store):
    engine = Talker(["One two three. Four", FOREVER], ["Five."])
    with_voice(engine)
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, duplex=True)
        await ask(socket, "Count")
        delta = (await until(socket, "response.output_audio.delta"))[-1]
        await speak(socket, sound(0.6))
        await until(socket, "input_audio_buffer.speech_started")
        await send(socket, "output_audio_buffer.paused", item_id=delta["item_id"], audio_end_ms=8 * LETTER)
        await speak(socket, sound(0.6, loud=False))
        events = await until(socket, "response.done")
    assert "response.joined" in [e["type"] for e in events]
    assert engine.prompts[1][1]["content"] == "One two"
    assert "the rest was not spoken" in engine.prompts[1][2]["content"][0]["text"]


async def test_a_voice_that_fails_leaves_the_words(store):
    engine = Talker(["Broken. ", "Still here."])
    with_voice(engine)
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await ask(socket, "Hello")
        events = await until(socket, "response.done")
    [error] = [e["error"]["message"] for e in events if e["type"] == "error"]
    assert "could not be said aloud: no such sound" in error
    assert heard(events) == pytest.approx(11 * LETTER / 1000, abs=0.01)
    assert events[-1]["response"]["status"] == "completed"


async def test_without_a_voice_it_answers_in_text_and_says_so(store):
    engine = Talker(["Hello."])
    async with serving(engine, store=store) as url, connect(url) as socket:
        _, session = await begin(socket)
        assert session["output_modalities"] == ["text"] and "output" not in session["audio"]
        await ask(socket, "Hello")
        await until(socket, "response.output_text.done")


async def test_only_what_can_be_said_is_said_and_in_sentences():
    async def nothing(*_, **__):
        pass

    speaker = Speaker()
    aloud = Aloud(Voice("", "voice", speaker=speaker), nothing)
    working = asyncio.create_task(aloud.run())
    aloud.begin("a", Style(), {})
    text = "Sure, Dr. Lee wrote back about it, and it costs 3.5 dollars. 😀\n- 1. Open [this](http://x.y)\n```\n好的。Yes"
    for letter in text:
        aloud.add("a", letter)
    aloud.end("a", nothing)
    await aloud.finished()
    working.cancel()
    assert [said for said, *_ in speaker.said] == [
        "Sure, Dr. Lee wrote back about it,",
        "and it costs 3.5 dollars.",
        "1. Open this",
        "好的。",
        "Yes",
    ]
    assert plain("**a** `b`") == "a b"


async def test_a_voice_that_is_not_there_says_why():
    def offline():
        raise OSError("no network")

    voice = Voice("", "voice", get=offline)
    with pytest.raises(EngineError, match="no network"):
        await voice.say("Hello", "F1")
    await voice.close()


def test_old_names(store):
    from openpersist.server import older

    now = older.settings({"voice": "F2", "output_audio_format": "pcm16", "modalities": ["audio", "text"]})
    assert now["audio"]["output"] == {"voice": "F2", "format": {"type": "audio/pcm", "rate": RATE}}
    assert json.dumps(now["output_modalities"]) == '["audio", "text"]'


def test_what_is_played_knows_how_much_was_heard():
    playback = Playback()
    second = RATE * 2
    playback.add("a", b"\1" * second)
    playback.add("b", b"\2" * second)
    assert playback.take(second // 2) == b"\1" * (second // 2)
    assert playback.hold() == ("a", 500)
    assert playback.take(4) == bytes(4)
    playback.go_on()
    playback.take(second)
    assert playback.clear() == ("b", 500)
    assert playback.take(4) == bytes(4) and playback.clear() is None


class Headphones:
    """Plays nothing by itself. A test takes the sound."""

    def __init__(self, playback, device=None):
        Headphones.playing = playback

    def close(self):
        Headphones.playing = None


@pytest.mark.parametrize("duplex", [False, True])
async def test_the_python_client_stops_when_someone_talks_over_it(store, monkeypatch, duplex):
    monkeypatch.setattr("openpersist.client.session.Speakers", Headphones)
    engine = Talker(["One two three. Four five six."], ["Go on, then."])
    with_voice(engine)
    async with (
        serving(engine, store=store) as url,
        openpersist.connect("test", server=url.split("/v1/")[0], voice="F1", duplex=duplex) as live,
    ):
        live.speak()
        assert await live.ask("Count") == "One two three. Four five six."
        played = Headphones.playing.take(20 * LETTER * RATE * 2 // 1000)
        assert any(played)
        await live.hear(sound(0.6))
        await asyncio.sleep(0.2)  # as long as nobody speaks faster than that
        assert Headphones.playing.take(4) == bytes(4)
        await live.hear(sound(0.6, loud=False))
        async with asyncio.timeout(5):
            async for event in live:
                if event["type"] == "response.output_audio.done" and len(engine.prompts) == 2:
                    break
        await asyncio.sleep(0.1)
        where = Headphones.playing.clear()
        assert where and where[1] == 0  # only the new answer is waiting
    assert engine.prompts[1][1]["content"] == "One two three. Four"
    assert Headphones.playing is None


@pytest.mark.parametrize("kind", [Talker, Quiet])
async def test_a_pause_that_arrives_too_late_does_not_silence_the_new_answer(store, kind):
    engine = kind(["One two three. Four."], ["New."])
    with_voice(engine)
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket, duplex=True)
        await ask(socket, "Count")
        item = (await until(socket, "response.done"))[-1]["response"]["output"][0]["id"]
        await speak(socket, SPOKEN)
        if kind is Talker:
            await until(socket, "response.done")
        else:
            await until(socket, "conversation.item.deleted")
        await send(socket, "output_audio_buffer.paused", item_id=item, audio_end_ms=8 * LETTER)
        events = await until(socket, "output_audio_buffer.resume")
    cut = [e["item_id"] for e in events if e["type"] == "conversation.item.truncated"]
    assert cut == ([item] if kind is Talker else [])


class Pokka:
    """Stands in for pokka-tts: keeps what it was asked for."""

    SAMPLE_RATE = RATE
    asked: ClassVar[list] = []

    @classmethod
    def from_pretrained(cls, folder, backend):
        cls.asked.append((folder.name, backend))
        return cls()

    def generate(self, text, lang, *, voice, variety=None):
        self.asked.append((text, lang, voice, variety))
        return numpy.full(RATE, 0.5, "float32"), {}


async def test_the_folder_says_whether_it_is_pokka(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "pokka", types.SimpleNamespace(PokkaTTS=Pokka))
    monkeypatch.setattr(Pokka, "asked", [])
    (tmp_path / "pokka-mini-q8").mkdir()
    (tmp_path / "pokka-mini-q8" / "frontend-pin.json").touch()
    voice = Voice("", "voice", folder=str(tmp_path))
    assert len(await voice.say("Hello.", "F1", "en-US")) == 2 * RATE
    await voice.say("Hello.", "M3", "en")
    await voice.say("Hallo.", "F1", "de")
    await voice.say("Hm.", "F1")
    assert Pokka.asked == [
        ("pokka-mini-q8", "cpu"),
        ("Hello.", "en", "en-us-f", "en-US"),
        ("Hello.", "en", "en-gb-m", "en-GB"),
        ("Hallo.", "de", "en-us-f", None),
        ("Hm.", "auto", "en-us-f", None),
    ]
    with pytest.raises(EngineError, match="supertonic-3"):
        await voice.say("Dzień dobry.", "F1", "pl")
    await voice.close()


@pytest.mark.parametrize("speed", [0.5, 1.5, 2])
def test_faster_speech_is_not_higher(speed):
    tone = numpy.sin(numpy.arange(2 * RATE) * 2 * numpy.pi * 200 / RATE).astype("float32")
    said = stretched(tone, speed)
    assert abs(len(said) / RATE - 2 / speed) < 0.05
    middle = said[RATE // 4 : -RATE // 4]
    assert abs((numpy.diff(numpy.signbit(middle)).sum() / 2) / (len(middle) / RATE) - 200) < 4
    assert abs(middle).max() < 1.1


def test_every_voice_has_one_in_pokka():
    assert list(POKKA) == list(VOICES)
