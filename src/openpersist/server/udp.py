"""One UDP port for all sessions over WebRTC, with the same number as the service's own port.

aioice, which finds the way between two ends for aiortc, takes a new port from the system for each session. Nobody can
let that through a firewall or a container without opening thousands of ports. Here all sessions share one. Whose a
packet is, says the name in the first ones from an address, which are STUN requests, and after that the address.
"""

import asyncio
import logging
import socket
import sys

from aioice import stun
from aioice.candidate import Candidate, candidate_foundation, candidate_priority
from aioice.ice import Connection, StunProtocol

log = logging.getLogger(__name__)

BUFFER = 4 * 1024 * 1024  # bytes; a new picture of a whole screen comes as a burst


class Port:
    def __init__(self, number: int):
        self.number = number
        self._shared: dict[str, _Shared] = {}  # by address of this machine

    async def candidates(
        self, connection: Connection, component: int, addresses: list[str]
    ) -> list[Candidate]:
        """In place of the connection's `get_component_candidates`, which takes a port from the system. That one still
        serves where another program has our port."""
        ours, rest = [], []
        for address in addresses:
            shared = await self._at(address)
            if shared is None:
                rest.append(address)
                continue
            candidate = Candidate(
                foundation=candidate_foundation("host", "udp", address),
                component=component,
                transport="udp",
                priority=candidate_priority(component, "host"),
                host=address,
                port=self.number,
                type="host",
            )
            protocol = StunProtocol(connection)
            protocol.local_candidate = candidate
            protocol.connection_made(_Place(shared, protocol))
            connection._protocols.append(protocol)
            ours.append(candidate)
        return ours + (await Connection.get_component_candidates(connection, component, rest) if rest else [])

    async def _at(self, address: str) -> "_Shared | None":
        """Opened when it is first needed, since a laptop gets new addresses as it moves."""
        if (shared := self._shared.get(address)) and not shared.transport.is_closing():
            return shared
        try:
            _, shared = await asyncio.get_running_loop().create_datagram_endpoint(
                _Shared, local_addr=(address, self.number)
            )
        except OSError as e:
            log.info("WebRTC can't use UDP port %s of %s: %s", self.number, address, e)
            return None
        # Two offers at once may both have come here, but the second could not have the port.
        self._shared[address] = shared
        return shared

    def close(self) -> None:
        for shared in self._shared.values():
            shared.transport.close()
        self._shared.clear()


class _Shared(asyncio.DatagramProtocol):
    """The port on one address of this machine."""

    def __init__(self):
        self.places: list[_Place] = []
        self._by_name: dict[str, _Place] = {}  # the name that the session's own end gave itself
        self._by_address: dict[tuple, _Place] = {}

    def connection_made(self, transport) -> None:
        self.transport = transport
        sock = transport.get_extra_info("socket")
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, BUFFER)
        if sys.platform == "win32":
            _ignore_unreachable(sock.fileno())

    def add(self, place: "_Place") -> None:
        self.places.append(place)
        self._by_name[place.name] = place

    def remove(self, place: "_Place") -> None:
        if place in self.places:
            self.places.remove(place)
            self._by_name.pop(place.name, None)
            for address in [a for a, p in self._by_address.items() if p is place]:
                del self._by_address[address]

    def datagram_received(self, data: bytes, address: tuple) -> None:
        address = address[:2]
        place = self._by_address.get(address)
        if data[:1] and data[0] < 4 and (new := self._of_stun(data)):  # RFC 7983: STUN begins with 0 to 3
            place = self._by_address[address] = new
        if place:
            place.protocol.datagram_received(data, address)

    def _of_stun(self, data: bytes) -> "_Place | None":
        try:
            message = stun.parse_message(data)
        except ValueError:
            return None
        if message.message_class == stun.Class.REQUEST:
            return self._by_name.get(str(message.attributes.get("USERNAME", "")).partition(":")[0])
        return next((p for p in self.places if message.transaction_id in p.protocol.transactions), None)

    def error_received(self, error: Exception) -> None:
        log.debug("UDP: %s", error)  # one client that can't be reached says nothing about the others


class _Place(asyncio.DatagramTransport):
    """A session's part of the port, which looks like a port of its own to aioice."""

    def __init__(self, shared: _Shared, protocol: StunProtocol):
        super().__init__()
        self.protocol, self.name = protocol, protocol.receiver.local_username
        self._shared, self._closed = shared, False
        shared.add(self)

    def sendto(self, data, addr=None) -> None:
        if not self._closed and not self._shared.transport.is_closing():
            self._shared.transport.sendto(data, addr)

    def get_extra_info(self, name, default=None):
        return self._shared.transport.get_extra_info(name, default)

    def is_closing(self) -> bool:
        return self._closed

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._shared.remove(self)
            asyncio.get_running_loop().call_soon(self.protocol.connection_lost, None)

    abort = close


def _ignore_unreachable(handle: int) -> None:
    """Otherwise a client that went away ends the port for all: Windows reports it as an error of the next read, after
    which asyncio stops reading in many versions of Python."""
    import ctypes

    no, got = ctypes.c_ulong(0), ctypes.c_ulong(0)
    set_option = ctypes.WinDLL("ws2_32").WSAIoctl
    set_option.argtypes = [
        ctypes.c_size_t,
        ctypes.c_ulong,
        *[ctypes.c_void_p, ctypes.c_ulong] * 2,
        *[ctypes.c_void_p] * 3,
    ]
    connection_reset = 0x9800000C  # SIO_UDP_CONNRESET
    set_option(handle, connection_reset, ctypes.byref(no), 4, None, 0, ctypes.byref(got), None, None)
