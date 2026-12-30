"""Has the model read what is new before anyone asks it for an answer.

A model server keeps what it has read of a prompt, and a new prompt that begins the same way goes on from there. So
the start of the next prompt, up to the newest frame, is sent as soon as it is known, and nothing is answered. The
answer then only waits for the last words. Nothing depends on this: if the guess was wrong, the answer comes as it
would without it.
"""

import asyncio
import logging
from collections.abc import Callable
from contextlib import suppress

from openpersist.server.engine import EngineError
from openpersist.server.metrics import metrics

log = logging.getLogger(__name__)

FREELY = 2  # readings after an answer that follow each other at once, if they are to be few
AT_ONCE = (
    0.01  # seconds in which an app that has said something also asks for the answer, if it wants one now
)
LONGEST = 16  # seconds between later ones; the pause doubles from one second on
Start = tuple[list[dict], list[dict]]  # messages and tools


class Ahead:
    def __init__(self, engine, customer: str, session: str, start: Callable[[], Start | None]):
        """`start` says how the next prompt will begin as far as anyone knows now, or None if that isn't clear."""
        self._engine, self._customer, self._session, self._start = engine, customer, session, start
        self.patient = False  # whether to read less and less while nobody asks for an answer
        self._readings = 0  # since the last answer
        self._news = asyncio.Event()
        self._answering = False
        self._rested = asyncio.Event()
        self._reading: asyncio.Task | None = None
        self._last: Start | None = None  # what is being read, or was read last

    def look(self) -> None:
        """Something is new, so the next prompt may begin in another way."""
        self._news.set()

    def hurry(self) -> None:
        """An answer will be wanted soon."""
        self._readings = 0
        self._rested.set()
        self.look()

    async def run(self) -> None:
        """Reads one thing at a time, and always the newest, so that frames never pile up."""
        try:
            while True:
                await self._news.wait()
                await asyncio.sleep(AT_ONCE)  # reading for an answer that is due already only holds it up
                self._news.clear()
                if self._answering or not (start := self._start()) or not self._worth_it(start):
                    continue
                self._last = start
                self._readings += 1
                self._reading = asyncio.create_task(
                    self._engine.read_ahead(*start, self._customer, self._session), name="read ahead"
                )
                await asyncio.wait({self._reading})
                if self._reading.cancelled():
                    self._last = None
                elif error := self._reading.exception():
                    self._last = None
                    if not isinstance(error, EngineError):
                        raise error
                    log.info("session %s: not read ahead: %s", self._session, error)
                await self._rest()
        finally:
            if self._reading:
                self._reading.cancel()

    async def _rest(self) -> None:
        """Freefall sends a picture for each blink of a text cursor. Reading them all took a third of the GPU's time."""
        if self.patient and self._readings >= FREELY and not self._answering:
            self._rested.clear()
            with suppress(TimeoutError):
                await asyncio.wait_for(self._rested.wait(), min(2 ** (self._readings - FREELY), LONGEST))

    def _worth_it(self, start: Start) -> bool:
        """A few more words are read faster than another request takes."""
        if not self._last or start[1] != self._last[1] or not _begins(start[0], self._last[0]):
            return True
        messages, known = start[0], self._last[0]
        more = messages[len(known) - 1]["content"]
        if len(messages) > len(known) or not isinstance(more, list):
            return len(messages) > len(known)
        return any(part["type"] != "text" for part in more[len(known[-1]["content"]) :])

    async def settled(self) -> None:
        """Waits for what is being read now."""
        if self._reading and not self._reading.done():
            await asyncio.wait({self._reading})

    async def make_way(self, messages: list[dict]) -> None:
        """Before an answer to this prompt: waits for what it needs, and breaks off what it doesn't."""
        self._answering = True
        known = self._last is not None and _begins(messages, self._last[0])
        outcome = "ready" if known else "missed"
        if self._reading and not self._reading.done():
            if known:
                outcome = "waited"
            else:
                self._reading.cancel()
            await asyncio.wait({self._reading})
        metrics.add("openpersist_read_ahead_total", model=self._engine.model, outcome=outcome)

    def answered(self) -> None:
        self._answering = False
        self._last = None  # what the answer wrote is new to the next prompt, and may have pushed this out
        self.hurry()


def _begins(messages: list[dict], start: list[dict]) -> bool:
    """Whether the prompt begins with this. The last message of the start may still get more parts."""
    if not start or len(start) > len(messages) or messages[: len(start) - 1] != start[:-1]:
        return False
    last, there = start[-1], messages[len(start) - 1]
    if not isinstance(last["content"], list):
        return last == there
    return there["role"] == last["role"] and there["content"][: len(last["content"])] == last["content"]
