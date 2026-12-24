"""WebRTC over IPv6 on Windows, where asyncio only sends to addresses in all four parts, and aioice names two."""

from aiortc import RTCPeerConnection


class _Whole:
    def __init__(self, transport):
        self._transport = transport

    def sendto(self, data, addr=None) -> None:
        self._transport.sendto(data, (*addr, 0, 0) if addr and len(addr) == 2 else addr)

    def __getattr__(self, name):
        return getattr(self._transport, name)


def name_in_full(peer: RTCPeerConnection) -> None:
    """Once the peer has its own addresses, which it has after `setLocalDescription`."""
    transports = {t.sender.transport for t in peer.getTransceivers()}
    if peer.sctp:
        transports.add(peer.sctp.transport)
    for transport in transports:
        for protocol in transport.transport.iceGatherer._connection._protocols:
            ours = protocol.local_candidate
            if ours.type == "host" and ":" in ours.host and not isinstance(protocol.transport, _Whole):
                protocol.transport = _Whole(protocol.transport)
