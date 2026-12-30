"""What was said out loud is kept until the server has it in words, and no longer."""

import asyncio

from openpersist.client import line
from openpersist.client.line import Hearing, Pulse

SECOND = bytes(200)  # at 100 samples a second


def heard(hearing):
    pieces = []
    while piece := hearing.next():
        pieces.append(piece.pcm)
    return pieces


def said(hearing, *pieces):
    for pcm in pieces:
        hearing.add(pcm)
    return heard(hearing)


def test_what_is_not_written_down_is_said_again_in_its_order():
    hearing = Hearing(100, True)
    said(hearing, b"one" * 2, b"two" * 2)
    hearing.started("a")
    said(hearing, b"three!")
    hearing.committed("a")
    said(hearing, b"quiet!")
    hearing.started("b")
    hearing.written("a")
    assert hearing.talks() == ["b"]
    hearing.add(b"later!")  # there is no connection
    hearing.again()
    assert heard(hearing) == [b"quiet!", b"later!"]


def test_silence_is_kept_for_a_while_only():
    hearing = Hearing(100, True)
    said(hearing, *[SECOND] * 100)
    hearing.again()
    assert len(heard(hearing)) == line.LEAD


def test_after_hours_without_a_connection_only_the_last_minute_counts():
    hearing = Hearing(100, True)
    said(hearing, SECOND)
    hearing.started("a")
    hearing.again()
    for _ in range(3600):
        hearing.add(SECOND)
    assert len(heard(hearing)) == line.MOST


def test_without_a_search_for_pauses_nothing_is_dropped_before_the_app_says_that_this_was_all():
    hearing = Hearing(100, False)
    said(hearing, *[SECOND] * 100, None)
    hearing.committed("a")
    hearing.again()
    assert len(heard(hearing)) == line.MOST + 1  # with the app's word at the end


async def test_a_line_that_falls_silent_is_dead_but_only_if_it_showed_life_before(monkeypatch):
    monkeypatch.setattr(line, "LISTEN", 0.01)
    ended = []

    class Socket:
        class transport:
            abort = staticmethod(lambda: ended.append(True))

    old, new = Pulse(Socket()), Pulse(Socket())
    assert not old.is_sign('{"type": "response.done"}')
    await asyncio.sleep(0.3)
    assert not ended
    assert new.is_sign('{"type": "session.alive"}')
    await asyncio.sleep(0.3)
    assert ended == [True]
