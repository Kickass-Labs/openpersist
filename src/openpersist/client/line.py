"""What it takes to survive a break: noticing it soon, and keeping what was said out loud until the server has it."""

import asyncio
from collections import deque
from dataclasses import dataclass

LISTEN = 0.5  # seconds between looks at whether the line is alive. The server shows it every second
LOST = 8  # looks in a row without a sign of life after which it is taken for dead
SIGN = '{"type": "session.alive"'
LEAD = (
    10.0  # seconds of sound kept that nobody has noticed speech in: a dead line takes a while to be noticed
)
MOST = 60.0  # seconds kept while there is no connection. What is older than that is no longer meant for now


class Pulse:
    """Notices within seconds that nothing arrives any more. A laptop that changes its network keeps its old connection,
    and nobody tells it that this is dead."""

    def __init__(self, socket):
        self._socket, self._silent, self._task = socket, 0, None

    def is_sign(self, message: str) -> bool:
        """To be asked about each message. Whether it only says that the server is there."""
        self._silent = 0
        if not message.startswith(SIGN):
            return False
        self._task = self._task or asyncio.create_task(self._listen())  # an older server never sends one
        return True

    def stop(self) -> None:
        if self._task:
            self._task.cancel()

    async def _listen(self) -> None:
        """Counts looks and not time, so that a program that was busy for a while doesn't take that for silence."""
        while self._silent < LOST:
            await asyncio.sleep(LISTEN)
            self._silent += 1
        self._socket.transport.abort()


@dataclass(eq=False)
class Piece:
    pcm: bytes | None  # None where the app said that this was all
    talk: str = ""  # the id of what was being said


class Hearing:
    """The server saves words and no sound, so what it has not written down yet is lost when the line breaks."""

    def __init__(self, rate: int, finds_pauses: bool):
        self._rate, self._finds_pauses = rate, finds_pauses
        self._sent: deque[Piece] = deque()
        self._waiting: deque[Piece] = deque()
        self._now = ""  # what is being said

    def add(self, pcm: bytes | None) -> None:
        self._waiting.append(Piece(pcm))
        self._shorten(self._waiting, MOST)

    def next(self) -> Piece | None:
        """What to send now. It is kept."""
        if not self._waiting:
            return None
        self._sent.append(piece := self._waiting.popleft())
        piece.talk = self._now
        if self._finds_pauses and not self._now:
            self._shorten(self._sent, LEAD)
        return piece

    def started(self, id: str) -> None:
        self._now = id
        self._name(id)

    def committed(self, id: str) -> None:
        self._name(id)
        self._now = ""

    def written(self, id: str) -> None:
        self._sent = deque(piece for piece in self._sent if piece.talk != id)

    def answered(self) -> None:
        for id in self.talks():
            if id != self._now:
                self.written(id)

    def talks(self) -> list[str]:
        """What the server may not have in words."""
        return [id for id in dict.fromkeys(piece.talk for piece in self._sent) if id]

    def again(self) -> None:
        """On a new connection, all that is kept has to be sent once more."""
        self._waiting.extendleft(reversed(self._sent))
        self._sent.clear()
        self._now = ""
        for piece in self._waiting:
            piece.talk = ""
        self._shorten(self._waiting, MOST)

    def _name(self, id: str) -> None:
        for piece in self._sent:
            piece.talk = piece.talk or id

    def _shorten(self, pieces: deque[Piece], most: float) -> None:
        """Drops the oldest, but none that would leave less than this."""
        more = sum(len(piece.pcm or b"") for piece in pieces if not piece.talk) - most * 2 * self._rate
        while pieces and not pieces[0].talk and more >= len(pieces[0].pcm or b""):
            more -= len(pieces.popleft().pcm or b"")
