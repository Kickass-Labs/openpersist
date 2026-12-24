"""Speech that is written down while it is being spoken, with a pretend speech model."""

import asyncio
import base64
import json

import numpy
import pytest
from service import receive, send, serving
from test_conversation import RATE, WAIT, Talker, begin, press, sound, speak, the_call, until
from test_early import PRESS, asked, listening
from websockets.asyncio.client import connect

import openpersist
from openpersist.server.models import load
from openpersist.server.words import Resampler, Words

DELTA = "conversation.item.input_audio_transcription.delta"
DONE = "conversation.item.input_audio_transcription.completed"
QUIET = sound(0.6, loud=False)


class Stream:
    heard, words, broken, language = 0.0, 0, False, None

    def set_option(self, name, value):
        assert name == "language"
        self.language = value

    def accept_waveform(self, rate, samples):
        if self.broken:
            raise RuntimeError("no more memory")
        self.heard += sum(abs(samples) > 0.01) / rate


class Recognizer:
    """Hears a word in every fifth of a second that is loud."""

    def __init__(self):
        self.streams = []

    def create_stream(self):
        self.streams.append(Stream())
        return self.streams[-1]

    def is_ready(self, stream):
        return (stream.words + 1) * 0.19 < stream.heard

    def decode_stream(self, stream):
        stream.words += 1

    def get_result(self, stream):
        return "".join(f" w{i}" for i in range(1, stream.words + 1))


def writer():
    return Words("", "words", recognizer=Recognizer())


def engine_with(*answers, hears=False):
    engine = Talker(*answers)
    engine.hears, engine.ears = hears, writer()
    return engine


async def test_words_come_while_they_are_spoken_and_are_there_for_the_answer(store):
    engine = engine_with(["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(0.6))
        first = (await until(socket, DELTA))[-1]  # and nobody has stopped speaking
        await speak(socket, sound(0.4) + QUIET)
        events = await until(socket, "response.done")
        [done] = [e for e in events if e["type"] == DONE]
        words = first["delta"] + "".join(e["delta"] for e in events if e["type"] == DELTA)
        assert done["transcript"] == words.strip() and done["item_id"] == first["item_id"]
        assert done["transcript"].startswith("w1 w2 w3 w4")
    assert engine.prompts[0][-1]["content"] == [{"type": "text", "text": done["transcript"]}]
    assert len(engine.ears._recognizer.streams) == 1 and not engine.recordings


async def test_the_model_acts_on_words_while_someone_speaks(store):
    engine = engine_with([WAIT], [press("A")], *([WAIT] for _ in range(9)))
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await receive(socket)
        await send(socket, "session.update", session={"tools": [PRESS], "audio": listening()})
        await speak(socket, sound(0.6))
        await asked(engine, 1)
        await speak(socket, sound(0.6))
        the_call(await until(socket, "response.done"))
    assert "w1 w2" in json.dumps(engine.prompts[0])
    assert len(engine.ears._recognizer.streams) == 1


async def test_a_recording_that_the_app_ends_itself_is_written_down_too(store):
    engine = engine_with(["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket, audio={"input": {"turn_detection": None}})
        await speak(socket, sound(1))
        await send(socket, "input_audio_buffer.commit")
        await send(socket, "response.create")
        events = await until(socket, "response.done")
        assert next(e for e in events if e["type"] == DONE)["transcript"].startswith("w1 w2")


async def test_cleared_sound_leaves_no_words(store):
    engine = engine_with(["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket, audio={"input": {"turn_detection": None}})
        await speak(socket, sound(2))
        await send(socket, "input_audio_buffer.clear")
        await speak(socket, sound(0.4))
        await send(socket, "input_audio_buffer.commit")
        events = await until(socket, DONE)
    assert len(events[-1]["transcript"].split()) <= 2


async def test_a_speech_model_that_fails_is_reported(store, monkeypatch):
    monkeypatch.setattr(Stream, "broken", True)
    engine = engine_with(["Pardon?"])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(1) + QUIET)
        events = await until(socket, "response.done")
        assert any(e["type"].endswith("transcription.failed") for e in events)


async def test_whole_recordings_can_be_written_down():
    from openpersist.server.audio import wav

    recording = {"input_audio": {"data": base64.b64encode(wav(sound(1), RATE)).decode()}}
    assert (await writer().write_down([recording, recording])).startswith("w1 w2 w3 w4")


async def test_the_last_word_is_followed_by_a_second_of_silence():
    following = writer().follow(RATE)
    following.hear(sound(0.2))
    already = len(following._waiting)
    following.end(0.4)
    assert len(following._waiting) - already == int(0.6 * RATE) * 2
    await following.now()


def test_a_folder_without_a_model_is_named(tmp_path):
    models = tmp_path / "models.toml"
    models.write_text(f"[words]\nengine = 'sherpa-onnx'\nfolder = '{tmp_path.as_posix()}'", encoding="utf-8")
    with pytest.raises(ValueError, match=r"encoder\*\.onnx"):
        load({"MODELS": str(models)})


async def test_an_app_can_say_which_language_is_spoken(store):
    engine = engine_with(["Fertig."], ["Fertig."])
    async with serving(engine, store=store, app="") as url:
        async with connect(url) as socket:
            session = (await begin(socket, audio={"input": {"transcription": {"language": "de"}}}))["id"]
            await speak(socket, sound(0.6) + QUIET)
            await until(socket, "response.done")
            await send(
                socket, "session.update", session={"audio": {"input": {"transcription": {"language": "?"}}}}
            )
            assert "language" in (await until(socket, "error"))[-1]["error"]["message"]
        async with connect(f"{url}{'&' if '?' in url else '?'}session={session}") as socket:
            described = (await receive(socket))["session"]
            assert described["audio"]["input"]["transcription"]["language"] == "de"
    assert engine.ears._recognizer.streams[0].language == "de"


async def test_without_a_language_the_model_finds_out(store):
    engine = engine_with(["Done."])
    async with serving(engine, store=store, app="") as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(0.6) + QUIET)
        await until(socket, "response.done")
    assert engine.ears._recognizer.streams[0].language == "auto"


async def test_the_python_client_can_name_the_language(store):
    engine, deaf = engine_with(["Fertig."]), Talker(["Done."])
    for one in (engine, deaf):  # a server that can't use it goes on without it
        async with (
            serving(one, store=store, app="") as url,
            openpersist.connect("test", server=url.split("/v1/")[0], language="de") as live,
        ):
            assert await live.ask("Hi")
            await live.hear(sound(0.6) + QUIET)
            await asyncio.sleep(0.2)
    assert engine.ears._recognizer.streams[0].language == "de"


@pytest.mark.parametrize("rate", [8_000, 22_050, 24_000, 44_100, 48_000])
def test_sound_keeps_its_pitch_and_loudness_at_the_rate_of_the_model(rate):
    resample = Resampler(rate)
    tone = numpy.sin(2 * numpy.pi * 440 * numpy.arange(rate) / rate).astype(numpy.float32)
    pieces = [resample(piece) for piece in numpy.array_split(tone, 37)]
    got = numpy.concatenate(pieces)
    assert abs(len(got) - 16_000) < 100
    wanted = numpy.sin(2 * numpy.pi * 440 * numpy.arange(len(got)) / 16_000)
    assert abs(got - wanted)[200:-200].max() < 0.02


def test_what_the_model_cannot_hold_does_not_come_back_as_another_tone():
    high = numpy.sin(2 * numpy.pi * 10_000 * numpy.arange(24_000) / 24_000).astype(numpy.float32)
    assert abs(Resampler(24_000)(high))[200:].max() < 0.02
