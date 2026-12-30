"""Live sessions for open models: video, sound and text go in, text and calls to your functions come out.

    async with openpersist.connect(instructions="...", tools=[function]) as live:
        live.watch(openpersist.screen)
        live.listen()
        print(await live.ask("What do you see?"))

The documentation is in this package: `openpersist docs` lists the pages, `openpersist docs python` prints one.
"""

from openpersist.client.devices import DeviceError, screen
from openpersist.client.session import LiveSession, SessionError, connect
from openpersist.client.tools import Tool, aims, background, once

__all__ = [
    "DeviceError",
    "LiveSession",
    "SessionError",
    "Tool",
    "aims",
    "background",
    "connect",
    "once",
    "screen",
]
