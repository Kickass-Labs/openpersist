"""Speech that is written down while it is being spoken, with a pretend speech model."""

import base64
import json

import pytest
from service import receive, send, serving
from test_conversation import RATE, WAIT, Talker, begin, press, sound, speak, the_call, until
from test_early import PRESS, asked, listening
from websockets.asyncio.client import connect

from openpersist.server.models import load
from openpersist.server.words import Words

DELTA = "conversation.item.input_audio_transcription.delta"
DONE = "conversation.item.input_audio_transcription.completed"
QUIET = sound(0.6, loud=False)


class Stream:
    heard, words, broken = 0.0, 0, False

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


def test_a_folder_without_a_model_is_named(tmp_path):
    models = tmp_path / "models.toml"
    models.write_text(f"[words]\nengine = 'sherpa-onnx'\nfolder = '{tmp_path.as_posix()}'", encoding="utf-8")
    with pytest.raises(ValueError, match=r"encoder\*\.onnx"):
        load({"MODELS": str(models)})
