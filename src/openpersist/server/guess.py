"""Has the model begin its answer in the pause after speech, before that pause is long enough to be the end of it.

If the speaker goes on, that is thrown away, and nobody hears of it. If not, and the prompt is what it was thought to
be, the answer goes on from there. It costs a request for each longer pause, so it is only for a model server of one's own.
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing

from openpersist.server.engine import EngineError

Asked = tuple[tuple, dict]  # what `stream` of a model server is called with


class Guess:
    def __init__(self, engine, asked: Callable[[], Awaitable[Asked | None]]):
        """`asked` waits until it is known what the model would be asked, or returns None if nothing."""
        self._engine, self._asked = engine, None
        self._parts: asyncio.Queue = asyncio.Queue()
        self._error: EngineError | None = None
        self._task = asyncio.create_task(self._begin(asked), name="guess")

    async def _begin(self, asked: Callable[[], Awaitable[Asked | None]]) -> None:
        try:
            if (now := await asked()) is None:
                return
            self._asked, (given, options) = now, now
            async with aclosing(self._engine.stream(*given, **options)) as parts:
                async for part in parts:
                    self._parts.put_nowait(part)
        except EngineError as e:
            self._error = e
        self._parts.put_nowait(None)

    def take(self, asked: Asked) -> AsyncIterator | None:
        """The answer to this, or None if that is not what the model was asked."""
        if self._asked != asked or self._error:
            return self.drop()
        return self._answer()

    async def _answer(self) -> AsyncIterator:
        try:
            while (part := await self._parts.get()) is not None:
                yield part
            if self._error:
                raise self._error
        finally:
            self.drop()

    def drop(self) -> None:
        self._task.cancel()
