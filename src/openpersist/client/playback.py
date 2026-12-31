"""Plays the answers aloud, and knows at every moment how much of them was heard."""

import threading
from collections import deque
from contextlib import suppress

from openpersist.client.devices import DeviceError

RATE = 24_000  # what the server sends


class Playback:
    """What is waiting to be heard. The sound system takes it piece by piece, from a thread of its own."""

    def __init__(self, rate: int = RATE):
        self._rate, self._lock = rate, threading.Lock()
        self._waiting: deque[tuple[str, bytearray]] = deque()
        self._now, self._played = "", 0  # the item that is playing, and how many bytes of it were
        self.held = False
        self._newest = ""
        self._dropped: deque[str] = deque(maxlen=20)  # more of these may be on its way

    def add(self, id: str, pcm: bytes) -> None:
        with self._lock:
            self._newest = id
            if id in self._dropped:
                return
            if self._waiting and self._waiting[-1][0] == id:
                self._waiting[-1][1].extend(pcm)
            else:
                self._waiting.append((id, bytearray(pcm)))

    def take(self, size: int) -> bytes:
        """The next bytes to be heard, filled up with silence."""
        out = bytearray()
        with self._lock:
            while self._waiting and not self.held and len(out) < size:
                id, pcm = self._waiting[0]
                if id != self._now:
                    self._now, self._played = id, 0
                piece = pcm[: size - len(out)]
                del pcm[: len(piece)]
                out += piece
                self._played += len(piece)
                if not pcm:
                    self._waiting.popleft()
        return bytes(out.ljust(size, b"\0"))

    def hold(self) -> tuple[str, int] | None:
        """Stops for now. Gives what was playing, and how many milliseconds of it were heard. None if nothing was."""
        with self._lock:
            self.held = True
            return self._where()

    def go_on(self) -> None:
        self.held = False

    def clear(self) -> tuple[str, int] | None:
        """Forgets what is waiting, and plays what comes next. Gives the same as `hold`."""
        with self._lock:
            where = self._where()
            self._dropped += {self._newest, *(id for id, _ in self._waiting)}
            self._waiting.clear()
            self.held = False
            return where

    def drop(self, id: str) -> None:
        """Forgets the rest of one item."""
        with self._lock:
            self._dropped.append(id)
            self._waiting = deque(it for it in self._waiting if it[0] != id)

    def _where(self) -> tuple[str, int] | None:
        if not self._waiting:
            return None
        id = self._waiting[0][0]
        return id, round(self._played / 2 / self._rate * 1000) if id == self._now else 0


class Speakers:
    """This computer's loudspeakers or headphones. They take what `playback` has until `close`."""

    def __init__(self, playback: Playback, device: int | str | None = None):
        try:
            import sounddevice  # on Linux it looks for PortAudio right here
        except OSError as e:
            raise DeviceError(
                "speaking needs PortAudio: sudo apt install libportaudio2, or the same from your system"
            ) from e
        self._playback = playback
        try:
            self._stream = sounddevice.RawOutputStream(
                RATE, RATE // 50, device, channels=1, dtype="int16", callback=self._fill
            )
            self._stream.start()
        except (sounddevice.PortAudioError, ValueError) as e:
            raise DeviceError(f"the loudspeakers can't be used: {e}") from e

    def _fill(self, data, *_) -> None:
        """Called from a thread of the sound system."""
        data[:] = self._playback.take(len(data))

    def close(self) -> None:
        with suppress(Exception):
            self._stream.close()
