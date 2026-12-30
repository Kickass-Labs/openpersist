"""The screen and the microphone of the computer that a program runs on. The sound system is made up here."""

import asyncio
import io
import logging
import os
import sys
import time
from types import SimpleNamespace

import pytest
from PIL import Image
from service import serving
from test_conversation import Talker

import openpersist
from openpersist.client import devices


class Streams(list):
    """Stands for the package `sounddevice`, and keeps the streams that were opened."""

    PortAudioError = type("PortAudioError", (Exception,), {})

    def RawInputStream(self, rate, blocksize, device, *, channels, dtype, callback):
        if device == "missing":
            raise ValueError("No input device matching 'missing'")
        assert (channels, dtype) == (1, "int16")
        stream = SimpleNamespace(rate=rate, size=2 * blocksize, say=callback, on=None)
        stream.start, stream.close = (
            (lambda: setattr(stream, "on", True)),
            (lambda: setattr(stream, "on", False)),
        )
        self.append(stream)
        return stream


@pytest.fixture
def streams(monkeypatch):
    streams = Streams()
    monkeypatch.setitem(sys.modules, "sounddevice", streams)
    return streams


def place(url):
    return url.split("/v1/")[0]


async def until(done):
    async with asyncio.timeout(5):
        while not done():
            await asyncio.sleep(0.01)


async def test_it_hears_the_microphone_until_the_session_ends(store, streams):
    engine = Talker(["Hello."])
    engine.hears = True
    async with (
        serving(engine, store=store) as url,
        openpersist.connect("test", server=place(url), pause=0.2) as live,
    ):
        live.listen()
        [microphone] = streams
        assert (microphone.rate, microphone.size, microphone.on) == (24_000, 2_400, True)

        def speak():
            for loud in [True] * 10 + [False] * 10:
                microphone.say(
                    (b"\x00\x40\x00\xc0" if loud else bytes(4)) * (microphone.size // 4), 0, None, None
                )

        await asyncio.to_thread(speak)  # sound systems call from a thread of their own
        async with asyncio.timeout(5):
            async for event in live:
                if event["type"] == "response.output_text.done":
                    break
        assert event["text"] == "Hello."
    assert not microphone.on


async def test_a_model_that_takes_no_sound_is_said_at_once(store, streams):
    engine = Talker()
    engine.hears = False
    async with (
        serving(engine, store=store) as url,
        openpersist.connect("test", server=place(url)) as live,
    ):
        with pytest.raises(openpersist.SessionError, match="test takes no sound"):
            live.listen()
    assert not streams


async def test_a_microphone_that_is_not_there_is_said_at_once(streams):
    with pytest.raises(openpersist.DeviceError, match="No input device"):
        devices.Microphone(24_000, "missing")


async def test_without_the_sound_library_it_says_what_to_install(monkeypatch):
    class Missing:
        def find_spec(self, name, *_):
            if name == "sounddevice":
                raise OSError("PortAudio library not found")

    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    monkeypatch.setattr(sys, "meta_path", [Missing(), *sys.meta_path])
    with pytest.raises(openpersist.DeviceError, match="libportaudio2"):
        devices.Microphone(24_000)


@pytest.mark.parametrize(("pcm", "warnings"), [(bytes(4_800), 1), (bytes(4_798) + b"\x01\x00", 0)])
async def test_a_microphone_that_gives_nothing_is_said_once(streams, caplog, pcm, warnings):
    microphone = devices.Microphone(24_000)
    for _ in range(3 * devices.QUIET * 10):
        streams[0].say(pcm, 0, None, None)
    with caplog.at_level(logging.WARNING):
        pieces = aiter(microphone)
        for _ in range(3 * devices.QUIET * 10):
            await anext(pieces)
    assert len(caplog.records) == warnings


async def test_a_picture_that_can_not_be_taken_is_said_once(store, caplog):
    tries = []

    def picture():
        tries.append(1)
        raise openpersist.DeviceError("not allowed")

    async with (
        serving(Talker(), store=store) as url,
        openpersist.connect("test", server=place(url)) as live,
    ):
        live.watch(picture, every=0.01)
        await until(lambda: len(tries) > 3)
    assert [r.getMessage() for r in caplog.records if "picture" in r.getMessage()] == [
        "no picture: not allowed"
    ]


def test_the_screen_is_a_small_jpeg(monkeypatch):
    class Camera:
        primary_monitor = "main"

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def grab(self, monitor):
            assert monitor == "main"
            return SimpleNamespace(size=(2560, 1600), bgra=b"\x00\x00\xff\x00" * (2560 * 1600))

    monkeypatch.setattr("mss.MSS", Camera)
    monkeypatch.setattr(devices, "_allowed_to_look", lambda: None)
    picture = Image.open(io.BytesIO(openpersist.screen()))
    assert (picture.format, picture.size) == ("JPEG", (1280, 800))
    red, green, blue = picture.getpixel((5, 5))
    assert red > 250
    assert max(green, blue) < 5


@pytest.mark.skipif(
    sys.platform == "linux" or not os.environ.get("CI"), reason="would ask to see a person's screen"
)
def test_the_screen_of_a_real_computer_can_be_seen():
    try:
        picture = Image.open(io.BytesIO(openpersist.screen()))
    except openpersist.DeviceError as e:
        pytest.skip(str(e))
    assert picture.format == "JPEG"
    assert 200 < max(picture.size) <= 1280


async def test_it_reads_what_is_typed(store, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("Hello\n\nBye\n"))
    engine = Talker(*[["Hm."]] * 3)
    async with (
        serving(engine, store=store) as url,
        openpersist.connect("test", server=place(url)) as live,
    ):
        live.read()
        await until(lambda: engine.prompts and "Bye" in str(engine.prompts[-1]))
    assert "Hello" in str(engine.prompts)


@pytest.fixture
def film(tmp_path):
    import cv2
    import numpy as np

    file = str(tmp_path / "film.avi")
    writer = cv2.VideoWriter(file, cv2.VideoWriter_fourcc(*"MJPG"), 20, (1920, 1080))
    for i in range(40):
        writer.write(np.full((1080, 1920, 3), i * 6, np.uint8))
    writer.release()
    return file


def test_a_camera_gives_its_newest_frame(film):
    look = openpersist.camera(film)

    def after(seconds):
        first = Image.open(io.BytesIO(look()))
        time.sleep(seconds)
        later = Image.open(io.BytesIO(look()))
        assert first.size == later.size == (1280, 720)
        return later.getpixel((9, 9))[0] - first.getpixel((9, 9))[0]

    try:
        # The next frame is only 6 brighter. A slow computer needs longer for more of them, and the film starts again.
        assert any(after(seconds) > 20 for seconds in (0.5, 0.5, 0.8, 0.8, 1.2, 1.2, 1.2))
    finally:
        look.close()


def test_a_camera_that_is_away_says_so_without_its_password(monkeypatch):
    monkeypatch.setattr(devices, "FIRST_FRAME", 0.2)
    look = openpersist.camera("rtsp://ann:secret@127.0.0.1:1/door")
    with pytest.raises(openpersist.DeviceError, match="rtsp://127.0.0.1:1/door gives no picture"):
        look()
    look.close()


def test_an_old_frame_is_never_shown_as_if_it_were_new(monkeypatch, film):
    monkeypatch.setattr(devices, "STALE", 0.3)
    look = openpersist.camera(film)
    look()
    look.source += ".gone"  # the line to the camera breaks, and what it showed last is not what is there now
    with pytest.raises(openpersist.DeviceError):
        for _ in range(100):  # the film is 2 seconds long, or more on a busy computer
            look()
            time.sleep(0.2)
    look.close()
