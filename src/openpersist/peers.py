"""What aiortc needs at both ends."""

import asyncio
from contextlib import suppress

from aiortc import RTCPeerConnection
from aiortc.rtcsctptransport import InitChunk

TO_CLOSE = 2  # seconds
AGAIN = 0.4  # seconds, at first and at least, until an event that nobody confirmed is sent again


class _Whole:
    """asyncio on Windows only sends to IPv6 addresses in all four parts, and aioice names two."""

    def __init__(self, transport):
        self._transport = transport

    def sendto(self, data, addr=None) -> None:
        self._transport.sendto(data, (*addr, 0, 0) if addr and len(addr) == 2 else addr)

    def __getattr__(self, name):
        return getattr(self._transport, name)


def improve(peer: RTCPeerConnection) -> None:
    """Once the peer has its own addresses, which it has after `setLocalDescription`."""
    if peer.sctp:
        _hurry(peer.sctp)
    transports = {t.sender.transport for t in peer.getTransceivers()}
    if peer.sctp:
        transports.add(peer.sctp.transport)
    for transport in transports:
        for protocol in transport.transport.iceGatherer._connection._protocols:
            ours = protocol.local_candidate
            if ours.type == "host" and ":" in ours.host and not isinstance(protocol.transport, _Whole):
                protocol.transport = _Whole(protocol.transport)


async def shut(peer: RTCPeerConnection) -> None:
    """aiortc also closes by itself when the other end goes away. If that is cancelled halfway, as at the end of a
    program, everyone else who closes would wait for it for good."""
    with suppress(TimeoutError):
        await asyncio.wait_for(peer.close(), TO_CLOSE)


def _hurry(events) -> None:
    """aiortc waits 3 seconds at first and 1 later. With a few packets lost, connecting then takes longer than a client
    waits for, and an event comes a second late."""
    events._rto = AGAIN
    update, send, ask_again = events._update_rto, events._send_chunk, events._t1_expired

    def update_and_stay_quick(trip: float) -> None:
        update(trip)
        events._rto = max(AGAIN, events._srtt + 4 * events._rttvar)

    async def send_rightly(chunk, verification_tag: int | None = None) -> None:
        # Both ends begin. Once aiortc knows the other end's tag, it puts that on its own beginning when it sends it
        # again, and the other end throws it away, for good if the answers to the first ones got lost.
        await send(chunk, 0 if isinstance(chunk, InitChunk) else verification_tag)

    def never_give_up() -> None:  # the other end may take longer; if it is gone, the connection below ends
        events._t1_failures = 0
        ask_again()

    events._update_rto, events._send_chunk = update_and_stay_quick, send_rightly
    events._t1_expired = never_give_up
