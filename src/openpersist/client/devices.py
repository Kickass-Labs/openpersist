"""This computer's screen and microphone, ready to give to a session: `live.watch(openpersist.screen)` and
`live.listen()`."""

import asyncio
import ctypes
import io
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import suppress

log = logging.getLogger(__name__)

WIDEST = 1280  # pixels of a picture's longer side; larger ones take longer and rarely help
NOTICEABLE = 40  # of 255: a JPEG alone differs by less from one picture to the next
SOME = 0.03  # of the pixels around a place, so that a blinking cursor is no change
CHUNK_MS = 50  # of sound in one piece
QUIET = 5  # seconds of nothing but zeros, which a real microphone never gives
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


def differs(before: bytes, now: bytes, x: float, y: float) -> bool:
    """Whether two pictures of a screen differ around a place, given from 0 to 1 across and down."""
    from PIL import Image, ImageChops

    if before == now:
        return False
    patches = []
    for picture in (before, now):
        with Image.open(io.BytesIO(picture)) as image:
            image = image.convert("L")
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
    return sum(counts[NOTICEABLE:]) > SOME * sum(counts)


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
