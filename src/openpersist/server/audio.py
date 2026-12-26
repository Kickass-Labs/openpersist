"""Finds where someone starts and stops speaking in a stream of 16-bit mono PCM."""

import io
import os
import wave
from array import array
from collections.abc import Iterator


def _silero() -> type:
    """Loads Silero so that it works in one thread. On Linux it otherwise uses four that wait for each other, and on a
    busy processor falls far behind the sound. It has no setting for that, only this variable, read while it loads. The
    variable must not stay, because a model server started from here would work in one thread too."""
    before = os.environ.get("OMP_THREAD_LIMIT")
    os.environ["OMP_THREAD_LIMIT"] = "1"
    try:
        from pysilero_vad import SileroVoiceActivityDetector
    finally:
        if before is None:
            del os.environ["OMP_THREAD_LIMIT"]
        else:
            os.environ["OMP_THREAD_LIMIT"] = before
    return SileroVoiceActivityDetector


SileroVoiceActivityDetector = _silero()

WINDOW_MS = 32  # what Silero looks at in one go
UNSURE = 0.15  # speech goes on until it is this much less likely than it had to be to begin
LOUD = 500  # root mean square, out of 32768
START_MS = 100  # this much loud sound in a row is speech, so that a click of the mouse is not
LEAD_MS = 300  # kept from before the speech was noticed
MAX_SECONDS = 30  # the longest recording that Gemma 4 takes; longer speech becomes several
MAX_SPEECH = 120  # seconds before speech is answered even without a pause


class Voice:
    """Tells speech from other sound with Silero's small network, which also works in noise and far from the microphone."""

    def __init__(self, threshold: float = 0.5):
        self._sure, self._likely = threshold, SileroVoiceActivityDetector()

    def __call__(self, window: bytes, rate: int, speaking: bool) -> bool:
        wanted = max(0.01, self._sure - UNSURE) if speaking else self._sure
        return self._likely.process_samples(_at_16_khz(window, rate)) >= wanted


class Loudness:
    """Every loud sound is speech. For tests, which have no voice."""

    def __init__(self, threshold: float = 0.5):
        pass

    def __call__(self, window: bytes, rate: int, speaking: bool) -> bool:
        return _loudness(window) >= LOUD


class Ear:
    def __init__(
        self,
        rate: int = 24_000,
        silence_ms: int | None = 500,
        threshold: float = 0.5,
        lead_ms: int = LEAD_MS,
    ):
        """`silence_ms` is how long a pause ends the speech. None leaves that to whoever calls `take`. `threshold` is
        how likely it must be that something is speech, and `lead_ms` is kept from before it was noticed."""
        self.rate, self.silence_ms, self.threshold, self.lead_ms = rate, silence_ms, threshold, lead_ms
        self._is_speech = DETECTOR(threshold) if silence_ms is not None else None
        self.speaking = False
        self._window = rate * WINDOW_MS // 1000 * 2  # in bytes
        self.heard_ms = 0  # since the session began
        self._loud = self._quiet = 0  # milliseconds in a row
        self.clear()

    def clear(self) -> None:
        """Forgets the sound so far. Whoever is speaking still is: some apps clear at each "started", and would get
        another one for the same speech, for ever."""
        self._kept, self._rest = bytearray(), b""
        self._spoken = 0  # milliseconds of speech in what is kept
        self._new, self._new_speech = (
            0,
            False,
        )  # milliseconds that `so_far` has not given yet, and if any is speech
        if not self.speaking:
            self._loud = 0

    @property
    def seconds(self) -> float:
        return len(self._kept) / 2 / self.rate

    def after(self, start: int) -> bytes:
        """The sound that is kept, from this byte on."""
        return bytes(memoryview(self._kept)[start:])

    @property
    def since_ms(self) -> int:
        """Where in the session the sound begins that is kept."""
        return max(0, self.heard_ms - round(self.seconds * 1000))

    @property
    def quiet_ms(self) -> int:
        """How long nobody has spoken, if this listens for that."""
        return self._quiet

    @property
    def new_ms(self) -> int:
        """How much sound came since `so_far`, while someone speaks. 0 if they said nothing in it."""
        return self._new if self.speaking and self._new_speech and self._spoken >= START_MS else 0

    def hear(self, pcm: bytes) -> Iterator[str]:
        """Takes in more sound. Yields "started" and "stopped" as they happen; call `take` at each "stopped"."""
        if self.silence_ms is None:
            self._kept += pcm
            return
        pcm = self._rest + pcm
        whole = len(pcm) - len(pcm) % self._window
        self._rest = pcm[whole:]
        for i in range(0, whole, self._window):
            window = pcm[i : i + self._window]
            self.heard_ms += WINDOW_MS
            loud = self._is_speech(window, self.rate, self.speaking)
            self._loud = self._loud + WINDOW_MS if loud else 0
            self._quiet = 0 if loud else self._quiet + WINDOW_MS
            self._kept += window
            self._spoken += WINDOW_MS if loud and self.speaking else 0
            self._new, self._new_speech = self._new + WINDOW_MS, self._new_speech or loud
            if not self.speaking:
                del self._kept[: -self.rate * (self.lead_ms + START_MS) // 1000 * 2]
                self._new, self._new_speech = min(self._new, self.lead_ms + START_MS), loud
                if self._loud >= START_MS:
                    self.speaking, self._spoken = True, self._loud
                    yield "started"
            elif self._quiet >= self.silence_ms or self.seconds >= MAX_SPEECH:
                self.speaking = False
                if self._spoken >= START_MS:  # or it was all cleared, and there is nothing to answer
                    yield "stopped"

    def take(self) -> list[bytes]:
        """Empties the buffer into WAV recordings, each short enough for the model."""
        recordings = self.so_far()
        self._kept.clear()
        return recordings

    def so_far(self) -> list[bytes]:
        """The same without emptying it, for a look at what is still being said."""
        kept, most = bytes(self._kept), self.rate * MAX_SECONDS * 2
        self._new, self._new_speech = 0, False
        return [wav(kept[i : i + most], self.rate) for i in range(0, len(kept), most)]


DETECTOR: type[Voice] | type[Loudness] = Voice


def _at_16_khz(pcm: bytes, rate: int) -> list[float]:
    """One window as 512 samples from -1 to 1. Each is the mean of those it stands for, or lies between two."""
    samples = array("h", pcm)
    step = rate / 16_000
    if step == 1:
        return [s / 32768 for s in samples]
    if step == 3:
        return [sum(samples[i : i + 3]) / 98304 for i in range(0, len(samples), 3)]
    last, out = len(samples) - 1, []
    for i in range(512):
        at = i * step
        left = int(at)
        right = min(left + 1, last)
        out.append((samples[left] + (samples[right] - samples[left]) * (at - left)) / 32768)
    return out


def _loudness(pcm: bytes) -> float:
    samples = array("h", pcm)
    return (sum(s * s for s in samples) / len(samples)) ** 0.5


def wav(pcm: bytes, rate: int) -> bytes:
    file = io.BytesIO()
    with wave.open(file, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return file.getvalue()
