"""TinyASR with a stand-in for its WebAssembly file, which has the same functions and hears the same in everything."""

import gzip
import threading

import numpy
import pytest
from service import serving
from test_conversation import RATE, Talker, begin, sound, speak, until
from test_words import DELTA, DONE, QUIET
from websockets.asyncio.client import connect

from openpersist.server import local
from openpersist.server.models import load
from openpersist.server.tiny import Broken, Recognizer
from openpersist.server.words import TinyWords, Words

wasmtime = pytest.importorskip("wasmtime")

# What each push gives, one after the other, and then nothing.
EVENTS = [
    '[{"type":"partial","open":[{"text":"Open"}],"tail":[{"text":"a..."}]}]',
    '[{"type":"partial","open":[{"text":"Open"},{"text":"the"}],"tail":[]}]',
    '[{"type":"commit","words":[{"text":"Open"},{"text":"the"},{"text":"file"},{"text":".","join":true,"end":0.25}]}]',
    '[{"type":"partial","open":[],"tail":[{"text":"Then"}]}]',
    '[{"text":"Then"},{"text":"rest..."}]',  # the last sentence, read again
]

PROGRAM = """(module
  (import "env" "now" (func (result f64)))
  (memory (export "memory") 4)
  (global $free (mut i32) (i32.const 8192))
  (global $sessions (mut i32) (i32.const 0))
  {texts}
  (func (export "tinyasr_alloc") (param i32) (result i32)
    (global.get $free)
    (global.set $free (i32.add (global.get $free) (i32.and (i32.add (local.get 0) (i32.const 31)) (i32.const -16)))))
  (func (export "tinyasr_dealloc") (param i32 i32))
  (func (export "tinyasr_load") (param i32 i32 i32 i32 i32 i32) (result i32) (i32.const {loads}))
  (func (export "tinyasr_lang_count") (param i32) (result i32) (i32.const 2))
  (func (export "tinyasr_lang") (param i32 i32) (result i32) (i32.mul (local.get 1) (i32.const 16)))
  ;; A recording is where it keeps count of its pushes. The first letter of its language is behind that.
  (func (export "tinyasr_session_new") (param i32 i32 i32 i32 i32 i32 i32) (result i32) (local i32)
    (global.set $sessions (i32.add (global.get $sessions) (i32.const 1)))
    (local.set 7 (i32.add (i32.const 4096) (i32.mul (global.get $sessions) (i32.const 16))))
    (i32.store8 offset=4 (local.get 7) (i32.load8_u (local.get 1)))
    (local.get 7))
  (func (export "tinyasr_session_free") (param i32) (i32.store8 offset=4 (local.get 0) (i32.const 0)))
  (global $told (mut i32) (i32.const 0))
  (global $heard (export "heard") (mut i32) (i32.const 0))
  (func (export "tinyasr_file_new") (param i32 i32 i32 i32 i32) (result i32)
    (global.set $heard (i32.const 0)) (global.set $told (i32.const 0)) (i32.const 1))
  (func (export "tinyasr_file_push") (param i32 i32 i32)
    (global.set $heard (i32.add (global.get $heard) (local.get 2))))
  (func (export "tinyasr_file_finish") (param i32))
  (func (export "tinyasr_file_free") (param i32))
  (func (export "tinyasr_file_next") (param i32) (result i32)
    (global.set $told (i32.add (global.get $told) (i32.const 1)))
    (select (i32.const 1280) (i32.const 0) (i32.eq (global.get $told) (i32.const 1))))
  (func (export "tinyasr_session_push") (param i32 i32 i32) (result i32) (local i32)
    (local.set 3 (i32.load (local.get 0)))
    (i32.store (local.get 0) (i32.add (local.get 3) (i32.const 1)))
    {push}
    (if (result i32) (i32.lt_u (local.get 3) (i32.const 4))
      (then (i32.add (i32.const 256) (i32.mul (local.get 3) (i32.const 256))))
      (else (i32.const 0)))))"""


def files(folder, loads=1, push=""):
    texts = {0: "en", 16: "de"} | {256 * i: event for i, event in enumerate(EVENTS, 1)}
    data = "".join(
        f'(data (i32.const {at}) "{text.replace(chr(34), chr(92) + chr(34))}")' for at, text in texts.items()
    )
    program = PROGRAM.replace("{texts}", data).replace("{loads}", str(loads)).replace("{push}", push)
    for name, content in {
        "web/tinyasr-relaxed.wasm": wasmtime.wat2wasm(program),
        "models/en-de.tzf.gz": gzip.compress(b"model"),
        "models/silero_vad.onnx.gz": gzip.compress(b"silence"),
    }.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(content)
    return folder


def pushed(recognizer, times, language="auto"):
    stream = recognizer.create_stream()
    stream.set_option("language", language)
    stream.accept_waveform(16_000, numpy.zeros(1600 * times, numpy.float32))
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    return stream


def spoken(stream):
    """The first letter of the language that the program was told."""
    return chr(stream._room._memory.read(stream._room._store, stream._session + 4, stream._session + 5)[0])


async def test_words_that_may_change_are_there_for_the_model_and_only_settled_ones_are_passed_on(tmp_path):
    sent = []

    async def on_words(more):
        sent.append(more)

    following = TinyWords("", "tiny", folder=str(files(tmp_path))).follow(16_000, on_words)
    heard = []
    for piece in (0, 0.1, 0.1, 0.1):  # behind the 0.2 seconds of silence that come first
        following.hear(sound(piece * 16_000 / RATE))
        heard.append(await following.now())
    assert heard == ["Open the", "Open the file.", "Open the file. Then", "Open the file. Then"]
    assert sent == ["Open the file."]
    following.end(0.5)
    assert await following.now() == "Open the file. Then rest"
    assert sent == ["Open the file.", " Then rest"]


async def test_in_a_pause_the_last_sentence_is_read_again_and_the_speaker_may_go_on(tmp_path):
    following = TinyWords("", "tiny", folder=str(files(tmp_path))).follow(16_000)
    following.hear(sound(0.3 * 16_000 / RATE))
    assert await following.now() == "Open the file. Then"
    following.hear(bytes(6_400), 0.2)
    assert following.over and await following.now() == "Open the file. Then rest"
    room = following._stream._room
    assert room._exports["heard"].value(room._store) == 0.45 * 16_000  # what came after the settled words
    following.hear(sound(0.2 * 16_000 / RATE))
    assert not following.over and await following.now() == "Open the file. Then rest"
    assert following.text == "Open the file."


def test_three_dots_that_only_say_that_more_may_come_are_left_out(tmp_path):
    assert pushed(Recognizer(files(tmp_path)), 1).open == "Open a"


async def test_an_answer_gets_the_words(store, tmp_path):
    engine = Talker(["Done."])
    engine.hears, engine.ears = False, TinyWords("", "tiny", folder=str(files(tmp_path)))
    async with serving(engine, store=store) as url, connect(url) as socket:
        await begin(socket)
        await speak(socket, sound(0.6) + QUIET)
        events = await until(socket, "response.done")
    whole = next(e for e in events if e["type"] == DONE)["transcript"]
    assert whole == "Open the file. Then rest" == "".join(e["delta"] for e in events if e["type"] == DELTA)
    assert engine.prompts[0][-1]["content"] == [{"type": "text", "text": "Open the file. Then rest"}]


def test_it_is_told_the_language(tmp_path):
    recognizer = Recognizer(files(tmp_path), "de")
    assert spoken(pushed(recognizer, 1)) == "d"
    assert spoken(pushed(recognizer, 1, "en-GB")) == "e"
    assert spoken(pushed(recognizer, 1, "fr")) == "d"  # which it doesn't know
    assert spoken(pushed(Recognizer(tmp_path), 1)) == "e"  # its first one
    with pytest.raises(ValueError, match="knows en, de, and not fr"):
        Recognizer(tmp_path, "fr")


def test_each_person_who_speaks_has_a_room_until_all_are_taken(tmp_path):
    recognizer = Recognizer(files(tmp_path), rooms=2)
    first, second, third = (pushed(recognizer, 3) for _ in range(3))
    assert first._room is third._room is not second._room
    assert {s.settled for s in (first, second, third)} == {"Open the file."}
    room, session = second._room, second._session
    del second
    assert room.taken == 0 and list(room.gone) == [session]
    fourth = pushed(recognizer, 1)
    assert fourth._room is room and not room.gone


def test_what_goes_wrong_is_said(tmp_path):
    with pytest.raises(ValueError, match=r"needs web/tinyasr-relaxed\.wasm"):
        Recognizer(tmp_path)
    with pytest.raises(ValueError, match="could not be loaded"):
        Recognizer(files(tmp_path, loads=0))
    with pytest.raises(Broken, match="TinyASR stopped"):
        pushed(broken := Recognizer(files(tmp_path, push="unreachable")), 1)
    assert broken._rooms == [] and broken.create_stream()._room in broken._rooms


def test_a_server_of_ones_own_can_have_it(tmp_path):
    models = tmp_path / "models.toml"
    folder = files(tmp_path / "tiny").as_posix()
    models.write_text(
        f'[speech]\nengine = "tinyasr"\nfolder = "{folder}"\nlanguage = "de"\n'
        '[a]\nurl = "http://a"\nears = "speech"',
        encoding="utf-8",
    )
    [model] = load({"MODELS": str(models)})
    assert model.ears._recognizer.result().language == "de"


def test_up_gets_it_from_its_makers(monkeypatch, tmp_path, capsys):
    taken = []

    class Fetcher:
        def get(self, file, to):
            taken.append(file.url)
            to.parent.mkdir(parents=True, exist_ok=True)
            to.touch()

    folder = local.speech_model(local.EARS["tinyasr-fr"], tmp_path, Fetcher())
    assert folder == local.speech_model(local.EARS["tinyasr-de"], tmp_path, Fetcher())
    assert len(taken) == 3 and all(
        url.startswith("https://raw.githubusercontent.com/dkaraush/tinyasr/c2e03f2") for url in taken
    )
    monkeypatch.setattr(local.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(local.Problem, match=r"openpersist\[tinyasr\]"):
        local._speech(Words, "tinyasr-fr", tmp_path, None, threading.Event())
