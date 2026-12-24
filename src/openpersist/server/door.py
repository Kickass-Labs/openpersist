"""Who may connect. On someone's own computer that is anyone who can reach the service, so `Door` lets everyone in.

`OneKey` is for a server of one's own that others can reach. A service for customers puts a door of its own here,
which knows their keys and limits.
"""

import hashlib
import hmac
import secrets
import time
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


SHORT = "ek_"  # how a short-lived key starts
LEAST = 16  # characters of a key. A short-lived key would let someone guess a shorter one at home


class OneKey(Door):
    """One key for the whole server. Web pages get short-lived ones made with it.

    Those are not kept anywhere: each says when it ends, and is signed with the key.
    """

    paths: ClassVar[Mapping[str, str]] = {"/v1/realtime/client_secrets": "POST"}

    def __init__(self, key: str):
        if len(key) < LEAST:
            raise ValueError(
                f"SERVER_KEY needs at least {LEAST} characters. `openssl rand -hex 32` makes one"
            )
        self._key = key.encode()

    async def who(self, key: str) -> Guest | None:
        given = key.encode(errors="replace")
        if hmac.compare_digest(given, self._key):
            return Guest()
        until, _, _ = key.removeprefix(SHORT).partition("-")
        signed = self._signed(key.rpartition("-")[0]).encode(errors="replace")
        right = key.startswith(SHORT) and hmac.compare_digest(given, signed)
        return Guest(any_page=True) if right and int(until) > time.time() else None

    async def answer(self, path: str, query: dict[str, str], guest: Guest) -> tuple[int, str | dict]:
        if guest.any_page:
            return 403, "a short-lived key can only open sessions\n"
        seconds = query.get("seconds", "60")
        if not seconds.isdecimal() or not 10 <= int(seconds) <= 3600:
            return 400, "seconds must be 10 to 3600\n"
        until = int(time.time()) + int(seconds)
        return 200, {"value": self._signed(f"{SHORT}{until}-{secrets.token_hex(8)}"), "expires_at": until}

    def _signed(self, start: str) -> str:
        return f"{start}-{hmac.new(self._key, start.encode(errors='replace'), hashlib.sha256).hexdigest()}"


def door(key: str) -> Door:
    """What the setting SERVER_KEY asks for."""
    return OneKey(key) if key else Door()
