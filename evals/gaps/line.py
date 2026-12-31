"""A line between two programs that can be cut."""

import asyncio
import threading
from contextlib import suppress


class Line:
    def __init__(self, port: int, to: tuple[str, int]):
        self.port, self.to, self.flows = port, to, set()
        self.down = False
        self.loop, up = asyncio.new_event_loop(), threading.Event()

        async def serve():
            await asyncio.start_server(self._connection, "127.0.0.1", port, limit=2**20)
            up.set()

        def run():
            self.loop.create_task(serve())
            self.loop.run_forever()

        threading.Thread(target=run, daemon=True).start()
        if not up.wait(5):
            raise OSError(f"port {port} can't be used")

    async def _connection(self, reader, writer):
        if self.down:
            return writer.transport.abort()
        try:
            there = await asyncio.open_connection(*self.to)
        except OSError:
            return writer.transport.abort()
        both = (writer, there[1])
        self.flows.add(both)
        ways = [
            asyncio.create_task(self._pass(reader, there[1])),
            asyncio.create_task(self._pass(there[0], writer)),
        ]
        await asyncio.wait(ways, return_when=asyncio.FIRST_COMPLETED)
        self.flows.discard(both)
        for end in both:
            end.close()
        for way in ways:
            way.cancel()

    async def _pass(self, reader, writer):
        with suppress(OSError):
            while data := await reader.read(65_536):
                writer.write(data)
                await writer.drain()

    def cut(self, seconds: float):
        """Ends every connection at once and takes no new one until the time is over."""

        def drop():
            self.down = True
            for flow in list(self.flows):
                for end in flow:
                    end.transport.abort()
            self.loop.call_later(seconds, lambda: setattr(self, "down", False))

        self.loop.call_soon_threadsafe(drop)
