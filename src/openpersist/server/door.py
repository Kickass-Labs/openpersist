"""Who may connect. On someone's own computer that is anyone who can reach the service, so `Door` lets everyone in.

A service for customers puts a door of its own here, which knows their keys and limits.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

from openpersist.server.engine import Usage


@dataclass(frozen=True)
class Guest:
    name: str = ""  # sessions open only for the guest who began them
    max_sessions: int | None = None  # at once; None leaves it to the service's own limit
    any_page: bool = False  # whether they may connect from any web page
    max_idle: float | None = None  # seconds that a session can stay open with nothing for the model to do
    stop: str = ""  # why they can't open or go on with a session right now


class Door:
    ice_servers = (
        ""  # what helps clients reach this service over WebRTC, as JSON in the form that browsers take
    )

    paths: ClassVar[Mapping[str, str]] = {}  # addresses that the door answers itself, and the method of each
    watches = False  # whether to call `still` and `used` while a session is open

    async def open(self) -> None:
        """Called once, when the store is open."""

    async def ice(self) -> str | None:
        """`ice_servers`, for one more client, or None if none can get here over WebRTC. A service whose relay wants a
        fresh password now and then asks for it here."""
        return self.ice_servers

    async def who(self, key: str) -> Guest | None:
        """None refuses them. The key is empty if they sent none."""
        return Guest()

    async def answer(self, path: str, query: dict[str, str], guest: Guest) -> tuple[int, str | dict]:
        """The HTTP status, and a text or what to send as JSON, for one of `paths`."""
        raise NotImplementedError

    async def still(self, guest: Guest) -> Guest | None:
        """The guest as things are now, or None if their key stopped working."""
        return guest

    async def used(self, guest: Guest, model: str, seconds: float, tokens: Usage) -> None:
        """What a session took since the last call."""
