"""This computer's screen and microphone, ready to give to a session: `live.watch(openpersist.screen)` and
`live.listen()`. Also a camera, and what is typed into the terminal."""

import asyncio
import ctypes
import io
import logging
import re
import sys
import threading
import time
from collections.abc import AsyncIterator
from contextlib import suppress
from pathlib import Path

log = logging.getLogger(__name__)

WIDEST = 1280  # pixels of a picture's longer side; larger ones take longer and rarely help
NOTICEABLE = 40  # of 255: a JPEG alone differs by less from one picture to the next
SOME = 0.03  # of the pixels around a place, so that a blinking cursor is no change
CHUNK_MS = 50  # of sound in one piece
QUIET = 5  # seconds of nothing but zeros, which a real microphone never gives
FIRST_FRAME = 15  # seconds that a camera may take to begin
STALE = 3  # seconds after which its last frame no longer shows what is there now
ALLOW = "System Settings > Privacy & Security"  # where a Mac's owner allows a program to see and hear


class DeviceError(Exception):
    """The screen or the microphone can't be used. The text says what to do."""


def screen() -> bytes:
    """A picture of the main screen now, as a JPEG at most 1280 pixels wide or high."""
    import mss  # only now, so that a program without a screen doesn't wait for it
    from PIL import Image

    _allowed_to_look()
    try:
        with mss.MSS() as camera:
            shot = camera.grab(camera.primary_monitor)
    except mss.ScreenShotError as e:
        raise DeviceError(f"the screen can't be seen: {e}") from e
    picture = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
    picture.thumbnail((WIDEST, WIDEST))
    file = io.BytesIO()
    picture.save(file, "JPEG", quality=80)
    return file.getvalue()


class camera:
    """A camera, ready to be watched: `live.watch(openpersist.camera())`.

    `source` is the number of a camera of this computer, or the address of one in the network, such as "rtsp://...", or
    a video file. It gives the newest frame, and connects again by itself. It is on from the first look until `close`.
    """

    def __init__(self, source: int | str = 0):
        try:
            import cv2
        except ImportError as e:
            raise DeviceError("a camera needs one more package; install openpersist[camera]") from e
        self._cv2, self.source = cv2, source
        self._newest, self._at = None, 0.0
        self._changed = threading.Condition()
        self._reader: threading.Thread | None = None
        self._closed = False

    def __call__(self) -> bytes:
        """The newest frame, as a JPEG at most 1280 pixels wide or high."""
        with self._changed:
            if self._closed:
                raise DeviceError("this camera was closed")
            first = self._reader is None
            if first:
                self._reader = threading.Thread(target=self._read, daemon=True)
                self._reader.start()
            fresh = self._changed.wait_for(self._is_fresh, FIRST_FRAME if first else STALE)
            frame = self._newest
        if not fresh or frame is None:
            hint = f" On a Mac, allow your terminal in {ALLOW} > Camera." if sys.platform == "darwin" else ""
            raise DeviceError(f"the camera {self._name()} gives no picture.{hint}")
        scale = WIDEST / max(frame.shape[:2])
        if scale < 1:
            frame = self._cv2.resize(frame, None, fx=scale, fy=scale, interpolation=self._cv2.INTER_AREA)
        return self._cv2.imencode(".jpg", frame, [self._cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    def close(self) -> None:
        with self._changed:
            self._closed = True
            self._changed.notify_all()

    def _name(self) -> str:
        """Without the password that the address of a network camera often holds."""
        return re.sub(r"//[^/@]*@", "//", str(self.source))

    def _is_fresh(self) -> bool:
        return self._closed or self._newest is not None and time.monotonic() - self._at < STALE

    def _read(self) -> None:
        """Takes every frame, because one that nobody takes waits in a queue, and what comes out then is old."""
        while not self._closed:
            film = self._cv2.VideoCapture(self.source)
            # A file has no pace of its own.
            pause = 1 / (film.get(self._cv2.CAP_PROP_FPS) or 25) if _is_file(self.source) else 0
            while not self._closed:
                there, frame = film.read()
                if not there:
                    break
                with self._changed:
                    self._newest, self._at = frame, time.monotonic()
                    self._changed.notify_all()
                time.sleep(pause)
            film.release()
            if not self._closed:
                time.sleep(0.5)


def _is_file(source: int | str) -> bool:
    return isinstance(source, str) and "://" not in source and Path(source).is_file()


async def typed() -> AsyncIterator[str]:
    """The lines typed into the terminal. With `input()`, a program waits for one more line before Ctrl+C ends it."""
    loop, lines = asyncio.get_running_loop(), asyncio.Queue()

    def read() -> None:
        with suppress(RuntimeError):  # the program is ending
            for line in sys.stdin:
                loop.call_soon_threadsafe(lines.put_nowait, line)
            loop.call_soon_threadsafe(lines.put_nowait, None)

    threading.Thread(target=read, daemon=True).start()
    while (line := await lines.get()) is not None:
        yield line


def size_of(picture: bytes, widest: int | None = None) -> tuple[int, int] | None:
    """Its width and height once it is no larger than `widest`, or None if it can't be read."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(picture)) as image:
            width, height = image.size
    except OSError:
        return None
    scale = min(1, widest / max(width, height)) if widest else 1
    return round(width * scale), round(height * scale)


def differs(before: bytes, now: bytes, x: float, y: float) -> bool:
    """Whether two pictures of a screen differ around a place, given from 0 to 1 across and down."""
    from PIL import ImageChops

    if before == now:
        return False
    old, new = _grey(before), _grey(now)
    patches = []
    for image in (old, new):
        wide, tall = image.width / 32, image.width / 51  # half of 80 by 50 pixels in a picture 1280 wide
        box = (
            x * image.width - wide,
            y * image.height - tall,
            x * image.width + wide,
            y * image.height + tall,
        )
        patches.append(image.crop([round(side) for side in box]))
    if patches[0].size != patches[1].size:
        return True
    counts = ImageChops.difference(*patches).histogram()
    return sum(counts[NOTICEABLE:]) > SOME * sum(counts) or _row_moved(old, new, y)


def _grey(picture: bytes):
    from PIL import Image

    with Image.open(io.BytesIO(picture)) as image:
        image.draft("L", image.size)  # a JPEG keeps its colours apart, and they need not even be unpacked
        return image.convert("L")


def _row_moved(before, now, y: float) -> bool:
    """Whether another row of a list is there now. Its button can look the same, so the rest of the row has to tell.

    Only a row that is now somewhere else counts, or one that was somewhere else before. In a table whose numbers change
    all the time, each click would otherwise be held back.
    """
    import numpy as np
    from PIL import Image

    wide = 320  # that is enough to tell words apart, and quick
    old, new = (
        np.asarray(
            image.resize((wide, round(image.height * 1280 / image.width)), Image.Resampling.BOX),
            dtype=np.int16,
        )
        for image in (before, now)
    )
    top = round(y * len(old)) - 25
    if old.shape != new.shape or top < 0 or top + 50 > len(old):
        return False

    def unlike(row, picture, at):
        return int((abs(row - picture[at : at + 50]) > NOTICEABLE).sum())

    here = unlike(old[top : top + 50], new, top)
    if here < 20:  # pixels: less than the shortest word
        return False
    elsewhere = [at for at in range(len(old) - 49) if abs(at - top) > 8]
    return any(
        unlike(row[top : top + 50], picture, at) <= here / 3
        for row, picture in ((old, new), (new, old))
        for at in elsewhere
    )


def _allowed_to_look() -> None:
    """Without this, a Mac gives a picture of the desktop with no windows on it, and no error."""
    if sys.platform != "darwin":
        return
    graphics = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    graphics.CGPreflightScreenCaptureAccess.restype = ctypes.c_bool
    graphics.CGRequestScreenCaptureAccess.restype = ctypes.c_bool
    if not graphics.CGPreflightScreenCaptureAccess() and not graphics.CGRequestScreenCaptureAccess():
        raise DeviceError(
            f"this Mac doesn't let your terminal see the screen. Allow it in {ALLOW} > Screen Recording, then quit the"
            " terminal and open it again"
        )


class Microphone:
    """16-bit mono sound from the microphone, in small pieces. It is on from the moment this is made until `close`."""

    def __init__(self, rate: int, device: int | str | None = None):
        try:
            import sounddevice  # on Linux it looks for PortAudio right here
        except OSError as e:
            raise DeviceError(
                "the microphone needs PortAudio: sudo apt install libportaudio2, or the same from your system"
            ) from e
        self._loop, self._pieces = asyncio.get_running_loop(), asyncio.Queue()
        self._rate, self._nothing = rate, 0
        try:
            self._stream = sounddevice.RawInputStream(
                rate, rate * CHUNK_MS // 1000, device, channels=1, dtype="int16", callback=self._heard
            )
            self._stream.start()
        except (sounddevice.PortAudioError, ValueError) as e:
            raise DeviceError(f"the microphone can't be used: {e}") from e

    def _heard(self, data, *_) -> None:
        """Called from a thread of the sound system."""
        with suppress(RuntimeError):  # the program is ending
            self._loop.call_soon_threadsafe(self._pieces.put_nowait, bytes(data))

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while True:
            pcm = await self._pieces.get()
            self._notice(pcm)
            yield pcm

    def _notice(self, pcm: bytes) -> None:
        """A Mac that doesn't let a program hear gives it zeros, and no error."""
        if self._nothing is None:
            return
        self._nothing = None if any(pcm) else self._nothing + len(pcm) // 2
        if self._nothing is not None and self._nothing >= QUIET * self._rate:
            self._nothing = None  # said once
            hint = (
                f" On a Mac, allow your terminal in {ALLOW} > Microphone." if sys.platform == "darwin" else ""
            )
            log.warning("the microphone gives no sound at all. Is it off or muted?%s", hint)

    def close(self) -> None:
        self._stream.close()
