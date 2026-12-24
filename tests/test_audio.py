"""Finding speech in sound, with real recordings."""

import os
import random
import subprocess
import sys
import wave
from array import array
from pathlib import Path

import pytest

from openpersist.server import audio
from openpersist.server.audio import Ear, Voice

SPEECH = Path(__file__).parent.parent / "evals" / "speech"


@pytest.fixture(autouse=True)
def real(monkeypatch, every_loud_sound_is_speech):
    monkeypatch.setattr(audio, "DETECTOR", Voice)


def recording(rate: int, volume: float = 1, noise: float = 0) -> bytes:
    """Someone speaks for 1.9 seconds, with 2 seconds before and after."""
    random.seed(1)
    with wave.open(str(SPEECH / "status.wav")) as file:
        speech = array("h", file.readframes(file.getnframes()))
    quiet = [0] * 32_000
    samples = [s * volume + random.gauss(0, noise) for s in (*quiet, *speech, *quiet)]
    step = 16_000 / rate
    return array("h", (int(samples[int(i * step)]) for i in range(int(len(samples) / step)))).tobytes()


def heard(ear: Ear, pcm: bytes) -> list[str]:
    size = ear.rate // 10 * 2
    return [what for i in range(0, len(pcm), size) for what in ear.hear(pcm[i : i + size])]


@pytest.mark.parametrize("rate", [8_000, 16_000, 24_000, 48_000])
@pytest.mark.parametrize("sound", [{}, {"noise": 600}, {"volume": 0.1}], ids=["clear", "noisy", "far away"])
def test_speech_is_found_at_every_rate(rate, sound):
    assert heard(Ear(rate), recording(rate, **sound)) == ["started", "stopped"]


@pytest.mark.parametrize("loudness", [0, 600, 3000])
def test_noise_is_not_speech(loudness):
    assert heard(Ear(16_000), recording(16_000, volume=0, noise=loudness)) == []


def test_the_beginning_is_kept():
    ear = Ear(16_000, lead_ms=300)
    pcm = recording(16_000)
    for i in range(0, len(pcm), 3200):
        if "stopped" in ear.hear(pcm[i : i + 3200]):
            [wav] = ear.take()
            assert 1.9 < len(wav) / 32_000 < 3
            return
    raise AssertionError("it never stopped")


def test_clearing_does_not_make_the_same_speech_start_again():
    ear, speech = Ear(16_000), recording(16_000)
    at = 16_000 * 2 * 3  # a second into the speech
    assert heard(ear, speech[:at]) == ["started"]
    ear.clear()
    assert heard(ear, speech[at:]) == ["stopped"]


def test_nothing_is_left_to_answer_when_everything_that_was_said_was_cleared():
    ear = Ear(16_000)
    assert heard(ear, recording(16_000)[: 16_000 * 2 * 3]) == ["started"]
    ear.clear()
    assert heard(ear, bytes(16_000 * 2 * 2)) == []
    assert heard(ear, recording(16_000)) == ["started", "stopped"]


@pytest.mark.skipif(sys.platform != "linux", reason="counts threads in /proc")
def test_finding_speech_takes_one_thread():
    """Several threads would wait for each other, and fall far behind on a busy processor."""
    code = """import os
from openpersist.server.audio import Voice
Voice()(bytes(1024), 16_000, False)
print(len(os.listdir("/proc/self/task")), os.environ.get("OMP_THREAD_LIMIT"))"""
    env = {k: v for k, v in os.environ.items() if k != "OMP_THREAD_LIMIT"}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert done.stdout.split() == ["1", "None"]  # the variable is gone again
