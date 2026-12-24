"""What a session needs around it: a place to be saved, and a door."""

import pytest

from openpersist.server import audio
from openpersist.server.door import Door
from openpersist.server.store import FileStore


@pytest.fixture
async def store(tmp_path):
    store = FileStore(tmp_path / "sessions.db")
    await store.open()
    yield store
    await store.close()


@pytest.fixture
def entry():
    """The door, and a key that it opens to, if it asks for one."""
    return Door(), ""


@pytest.fixture
def program(tmp_path):
    """The service as a program: its module, and where it saves sessions."""
    return "openpersist.server.app", {"SESSIONS_FILE": str(tmp_path / "sessions.db")}


@pytest.fixture(autouse=True)
def every_loud_sound_is_speech(monkeypatch):
    """Tests make up their sound, and Silero would not take that for a voice. tests/test_audio.py tests it."""
    monkeypatch.setattr(audio, "DETECTOR", audio.Loudness)
