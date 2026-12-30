"""The second way in: a session over WebRTC, for web pages and phones on poor lines.

A page sends its offer to `POST /v1/realtime/calls`, as at OpenAI. The same events then go over a data channel, sound
comes in as Opus, and the screen or camera as real video, which takes far less of the line than pictures do.

A `Call` looks like a WebSocket to the session behind it. It turns what it hears and sees into the events that a
client would send over a WebSocket, so a session can be opened one way and picked up the other.
"""

import asyncio
import base64
import json
import logging
import socket
import time
from dataclasses import dataclass
from fractions import Fraction
from ipaddress import ip_address

import av
from aioice.candidate import candidate_foundation as host_foundation
from aiortc import RTCConfiguration, RTCIceCandidate, RTCIceServer, RTCPeerConnection, RTCSessionDescription
from aiortc.jitterbuffer import JitterBuffer
from aiortc.mediastreams import MediaStreamError
from aiortc.rate import BandwidthUsage
from aiortc.rtcrtpreceiver import NackGenerator
from aiortc.rtp import RtcpSrPacket
from websockets.exceptions import ConnectionClosedError

from openpersist.peers import improve, shut
from openpersist.pictures import jpeg, spots
from openpersist.server.udp import Port

log = logging.getLogger(__name__)

RATE = 24_000  # what a session expects unless it is told otherwise
SOUND_WAITS = 32  # packets of 20 ms that may wait for a lost one; a power of 2
SOUND_MS = 40  # of sound in one event
LOOK_EVERY = 0.5  # seconds between looks at the video
SETTLES = (
    1  # second without a change until the picture is shown once more, because video sharpens after a change
)
CHANGED = 4  # of 255: how much brighter or darker a spot must be to count as a change, and not as noise
# Video usually goes from 16 for black to 235 for white, but Chromium sends screens and canvases from 0 to 255, and
# says so only in an extension that aiortc doesn't read. Taken for the usual kind, light greys would turn white.
BLACK, WHITE = 13, 238
# A frame counts as taken after a result if it was taken this many seconds after the result came. The two travel
# separately, and a frame that was already on its way shows the screen as it was before.
MARGIN = 0.1
TOO_FAR = 1.5  # seconds between that and what our own clients say, above which one of the clocks is wrong
STILL = 1  # second without anything new after which the source is taken to have nothing new to show
WAIT_FOR_FRAME = 4  # seconds that an answer waits for a frame taken after the results
SINCE_1900 = 2_208_988_800  # seconds until 1970, where other clocks begin
VIDEO_CLOCK = 90_000  # ticks a second in packets of video
START_KBITS = 4_000
TELLING = 30_000  # bytes of one picture, from which on its packets say how fast the line is
LEAST_BITS, MOST_BITS = 300_000, 4_000_000  # a second, for the video
ASK_AGAIN = 0.2  # seconds until a lost packet is asked for again
SETTLE_MS = 300  # until a lower bitrate shows
DRIFT = 0.0002  # how much faster or slower the other clock may run
MAX_WAITING = 2_000  # events that the session has not dealt with
LOOK_UP = 1  # second to find the addresses of the name that a client has for this machine
NAMED = 2_130_706_175  # how good a way that is: a little worse than an address that this machine knows itself
GOODBYE = 1  # second for the last events to go out
OURS = "openpersist"  # the protocol that our own clients name for the data channel
ALIVE_EVERY = (
    1  # second between two signs of life for them. ICE alone takes 7 seconds or more to notice a break
)


@dataclass(frozen=True)
class Seen:
    frame: av.VideoFrame
    taken: float  # on the clock of whoever sent it
    came: float  # on ours


@dataclass(frozen=True)
class Came:
    """A message from the client, and when it came."""

    text: str
    at: float


class Sound(bytes):
    """Some of what was heard."""


class Look:
    """Time to look at the video."""


class _Rate:
    """How fast the client may send its video. aiortc allows little more than what came lately. That is next to nothing
    for a screen that stands still, and then the first picture after a change is held back on every line."""

    def __init__(self):
        self._bits, self._cut_at, self._at = MOST_BITS, 0, None

    def feedback_interval(self) -> int:
        return 500  # milliseconds

    def update(self, usage: BandwidthUsage, throughput: int | None, now: int) -> int:
        if usage == BandwidthUsage.OVERUSING:  # packets come later and later, so they queue up somewhere
            if now - self._cut_at > SETTLE_MS:
                self._cut_at = now
                self._bits = max(LEAST_BITS, 0.7 * self._bits, min(0.85 * (throughput or 0), self._bits))
        elif usage == BandwidthUsage.NORMAL and self._at is not None:
            self._bits = min(MOST_BITS, self._bits * 1.1 ** ((now - self._at) / 1000))
        self._at = now
        return round(self._bits)


class Trains:
    """How much the line takes, from the packets of one picture: they leave close together, and a slow line spreads
    them. Our own clients are told, and send the next picture as fast as that."""

    def __init__(self):
        self._picture, self._began, self._at, self._size, self._best = None, 0.0, 0.0, 0, 0

    def add(self, picture: int, size: int, now: float) -> None:
        if picture != self._picture:
            self._end()
            self._picture, self._began, self._size = picture, now, 0  # the first one only starts the clock
        else:
            self._size += size
        self._at = now

    def bits(self) -> int:
        """A second, at best since this was last asked; 0 if no picture was large enough to tell."""
        self._end()
        best, self._best, self._picture = self._best, 0, None
        return best

    def _end(self) -> None:
        if self._size >= TELLING:
            self._best = max(self._best, round(self._size * 8 / max(self._at - self._began, 0.001)))
        self._size = 0


def ice_servers(text: str) -> list[RTCIceServer]:
    """From JSON, written as browsers take it. Without any, a client must be able to reach this machine directly."""
    servers = json.loads(text) if text.strip() else []
    return [RTCIceServer(s["urls"], s.get("username"), s.get("credential")) for s in servers]


class Call:
    def __init__(self, hears: bool, servers: list[RTCIceServer], port: Port | None = None):
        """`port` is the one that all sessions share. Where servers are named to help, those find the way instead."""
        self.asked = None  # set by the service, as on a WebSocket
        self._hears, self._port = hears, None if servers else port
        self._relayed = any("turn" in url for server in servers for url in _listed(server.urls))
        self._peer = RTCPeerConnection(RTCConfiguration(iceServers=servers))
        self._channel = None
        self._ready, self._over = asyncio.Event(), asyncio.Event()
        self._inbox: asyncio.Queue[Came | Sound | Look | None] = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []
        self._newest: Seen | None = None
        self._new_frame = asyncio.Event()
        self._behind: float | None = (
            None  # our clock minus theirs, and the shortest time that a frame took to come
        )
        self._report: tuple[float, int] | None = (
            None  # their wall clock and the time in their packets, at one moment
        )
        self._mapper = None  # from the time in the packets to that of the frames
        self._result_came: float | None = None  # until the answer to it is asked for
        self._trains = Trains()
        self._rest = bytearray()  # sound that does not fill an event yet
        self._shown, self._spots = "", b""  # the last picture that the session was given
        self._full_range = False
        self._changed_at, self._settled = 0.0, True

    async def answer(self, offer: str, address: str = "", host: str = "") -> str:
        """Takes the client's description of the connection and returns ours. `address` is where the client is, and `host`
        what it calls this machine."""
        if "m=application" not in offer:
            raise ValueError("no data channel is offered")
        self._peer.on("datachannel", self._take_channel)
        self._peer.on("track", self._take_track)
        self._peer.on("connectionstatechange", self._check_state)
        lines = [line for line in offer.splitlines(keepends=True) if not _is_no_help(line)]
        await self._peer.setRemoteDescription(RTCSessionDescription("".join(lines), "offer"))
        if self._relayed and address:
            # A relay only lets in those that we wrote to first. The port doesn't matter, and nobody knows it yet.
            guess = RTCIceCandidate(1, "client", address, 9, 1, "udp", "host", sdpMLineIndex=0)
            await self._peer.addIceCandidate(guess)
        if self._port:
            for transceiver in self._peer.getTransceivers():
                self._share(transceiver.sender.transport)
            self._share(self._peer.sctp.transport)
        await self._peer.setLocalDescription(await self._peer.createAnswer())
        improve(self._peer)
        answer = _tuned(self._peer.localDescription.sdp)
        return _also_at(await _addresses(host), self._port.number, answer) if self._port and host else answer

    def _share(self, transport) -> None:
        connection = transport.transport.iceGatherer._connection

        async def candidates(component: int, addresses: list[str], timeout: int = 5):
            return await self._port.candidates(connection, component, addresses)

        connection.get_component_candidates = candidates

    async def ready(self, timeout: float) -> bool:
        """Waits until events can go both ways. False if that never happens."""
        try:
            await asyncio.wait_for(self._ready.wait(), timeout)
        except TimeoutError:
            return False
        return not self._over.is_set()

    # What a session uses

    @property
    def films(self) -> bool:
        """Whether there is video. Answers then wait here for a fresh frame, and the session doesn't have to."""
        return self._newest is not None

    async def send(self, text: str) -> None:
        if self._over.is_set() or self._channel is None or self._channel.readyState != "open":
            raise ConnectionClosedError(None, None)
        try:
            self._channel.send(text)
        except ValueError:  # clients say how much they take at once, usually 256 KB
            await self.close(1009, "an event was too large for WebRTC; use a WebSocket for this session")
            raise ConnectionClosedError(None, None) from None

    async def __aiter__(self):
        while (got := await self._inbox.get()) is not None:
            match got:
                case Came():
                    async for event in self._pass_on(got):
                        yield event
                case Sound():
                    yield _heard(got)
                case Look():
                    if event := await self._look():
                        yield event

    async def close(self, code: int = 1000, reason: str = "") -> None:
        """A data channel closes without saying why, so the reason goes ahead as an event of its own."""
        if self._over.is_set():
            return
        if self._channel and self._channel.readyState == "open":
            self._channel.send(json.dumps({"type": "session.closed", "code": code, "reason": reason}))
            waited = 0.0
            while self._channel.bufferedAmount and waited < GOODBYE:
                await asyncio.sleep(0.02)
                waited += 0.02
        self._end()

    async def finish(self) -> None:
        """Lets go of everything."""
        self._end()
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await shut(self._peer)

    # What comes in

    def _end(self) -> None:
        self._over.set()
        self._ready.set()
        self._new_frame.set()
        self._inbox.put_nowait(None)

    def _check_state(self) -> None:
        if self._peer.connectionState in ("failed", "closed"):
            self._end()

    def _take_channel(self, channel) -> None:
        if self._channel is not None:  # one is enough
            channel.close()
            return
        self._channel = channel
        channel.on("message", self._take_message)
        channel.on("close", self._end)
        if channel.protocol == OURS:
            self._tasks.append(asyncio.create_task(self._show_life()))
        self._ready.set()

    async def _show_life(self) -> None:
        while not self._over.is_set() and self._channel.readyState == "open":
            if not self._channel.bufferedAmount:  # otherwise something is on its way already
                self._channel.send(json.dumps({"type": "session.alive", "line_bits": self._trains.bits()}))
            await asyncio.sleep(ALIVE_EVERY)

    def _take_message(self, message: str | bytes) -> None:
        text = message if isinstance(message, str) else message.decode(errors="replace")
        self._put(Came(text, _now()))

    def _put(self, what: Came | Sound | Look) -> None:
        if self._inbox.qsize() > MAX_WAITING:
            log.warning("a client sends more than its session can deal with")
            self._end()
        else:
            self._inbox.put_nowait(what)

    def _take_track(self, track) -> None:
        self._tasks.append(
            asyncio.create_task(self._hear(track) if track.kind == "audio" else self._watch(track))
        )
        if track.kind == "audio":
            # aiortc keeps 60 ms back for an even flow. Nobody listens to it here, and it is in order without that.
            receiver = next(r for r in self._peer.getReceivers() if r.track is track)
            receiver._RTCRtpReceiver__jitter_buffer = JitterBuffer(SOUND_WAITS)
            # Nor does it ask for lost sound again, and then words are missing.
            receiver._RTCRtpReceiver__nack_generator = lost = NackGenerator()
            self._tasks.append(asyncio.create_task(self._ask_for_sound(receiver, lost)))
        if track.kind == "video":
            self._listen_for_reports()
            self._tasks.append(asyncio.create_task(self._look_often()))

    async def _ask_for_sound(self, receiver, lost: NackGenerator) -> None:
        """What was asked for may get lost too."""
        while True:
            await asyncio.sleep(ASK_AGAIN / 4)
            now = time.monotonic()
            for number, since in list(lost.missing.items()):
                if now - since > SOUND_WAITS * 0.02:
                    del lost.missing[number]  # nobody waits for it any more
            if lost.missing and now - lost.last_request >= ASK_AGAIN:
                lost.last_request = now
                source = next(iter(receiver._RTCRtpReceiver__remote_streams), None)
                await receiver._send_rtcp_nack(source, sorted(lost.missing))

    async def _hear(self, track) -> None:
        to_mono, kept = av.AudioResampler("s16", "mono", RATE), self._rest
        size = RATE * 2 * SOUND_MS // 1000
        while (frame := await _next(track)) is not None:
            for part in to_mono.resample(frame):
                kept += bytes(part.planes[0])[: part.samples * 2]
            while len(kept) >= size:
                self._put(Sound(kept[:size]))
                del kept[:size]
                if not self._hears:  # the session says once that this model takes no sound
                    while await _next(track) is not None:
                        pass
                    return

    async def _watch(self, track) -> None:
        told = False
        while (frame := await _next(track)) is not None:
            came, taken = _now(), float(frame.pts * (frame.time_base or Fraction(1, 90_000)))
            behind = came - taken
            if self._newest and self._behind is not None:
                behind = min(behind, self._behind + DRIFT * (came - self._newest.came))
            self._behind = behind
            self._newest = Seen(frame, taken, came)
            self._new_frame.set()
            if not told and self._channel and self._channel.readyState == "open":
                told = True  # until then, a client that must be sure sends pictures
                self._channel.send(json.dumps({"type": "input_image_buffer.video_started"}))

    def _listen_for_reports(self) -> None:
        """Senders say every second or so what time it was for them at which point of the video."""
        receiver = next(r for r in self._peer.getReceivers() if r.track.kind == "video")
        self._mapper, handle = receiver._RTCRtpReceiver__timestamp_mapper, receiver._handle_rtcp_packet

        async def look(packet) -> None:
            if isinstance(packet, RtcpSrPacket):
                info = packet.sender_info
                self._report = info.ntp_timestamp / 2**32 - SINCE_1900, info.rtp_timestamp
            await handle(packet)

        receiver._handle_rtcp_packet = look
        take = receiver._handle_rtp_packet

        async def measure(packet, *args, **more) -> None:
            self._trains.add(packet.timestamp, len(packet.payload), _now())
            await take(packet, *args, **more)

        receiver._handle_rtp_packet = measure
        receiver._RTCRtpReceiver__remote_bitrate_estimator.rate_control = _Rate()
        ask, asked = receiver._send_rtcp_nack, {}

        async def ask_once(ssrc: int, lost: list[int]) -> None:
            """aiortc asks for all that is missing whenever one more packet is. On a poor line, the same packets then come
            many times over, and nothing else gets through."""
            now = _now()
            for number in [n for n, at in asked.items() if now - at >= ASK_AGAIN]:
                del asked[number]
            if new := [n for n in lost if n not in asked]:
                asked.update(dict.fromkeys(new, now))
                await ask(ssrc, new)

        receiver._send_rtcp_nack = ask_once

    def _on_video(self, moment: object) -> float | None:
        """A moment that one of our clients names, on the clock of the frames: the time in the packets, or their wall
        clock in milliseconds."""
        match moment:
            case {"rtp": int(rtp)}:
                pass
            case {"ms": int() | float() as ms} if self._report:
                at, rtp = self._report
                rtp += round((ms / 1000 - at) * VIDEO_CLOCK)
            case _:
                return None
        newest = round(self._newest.taken * VIDEO_CLOCK)
        ahead = (
            rtp - self._mapper._origin - newest + 2**31
        ) % 2**32 - 2**31  # it starts again after 13 hours
        return (newest + ahead) / VIDEO_CLOCK

    async def _look_often(self) -> None:
        looked = None
        while True:
            await asyncio.sleep(LOOK_EVERY)
            if self._newest is not looked or not self._settled:
                looked = self._newest
                self._put(Look())

    # What the session gets

    async def _pass_on(self, message: Came):
        try:
            event = json.loads(message.text)
        except ValueError:
            event = None  # the session says what is wrong with it
        match event:
            case {"type": "session.update", "session": {"audio": {"input": {"format": _}}}}:
                del event["session"]["audio"]["input"]["format"]  # that is settled between the two ends
                yield json.dumps(event)
                return
            case {"type": "conversation.item.create", "item": {"type": "function_call_output"}}:
                self._result_came = message.at
            case {"type": "input_audio_buffer.commit" | "response.create"} if self._rest and self._hears:
                yield _heard(bytes(self._rest))
                self._rest.clear()
        match event:
            case {"type": "response.create"}:
                await self._wait_for_fresh_frame(event.get("frame_after"))
                if picture := await self._look(answering=True):
                    yield picture
        yield message.text

    async def _wait_for_fresh_frame(self, moment: object) -> None:
        """After a result, until there is a frame that was taken later. Otherwise the model could think that what it
        did changed nothing, and do it again. Our own clients name the moment from which on frames show what changed."""
        came, self._result_came = self._result_came, None
        if came is None or self._newest is None:
            return
        after = came - self._behind + MARGIN
        exact = self._on_video(moment)
        if exact is not None and after - TOO_FAR < exact < after:
            after = exact
        give_up, packets = _now() + WAIT_FOR_FRAME, await self._packets()
        still_at = max(self._newest.came, came) + STILL
        while self._newest.taken < after and not self._over.is_set():
            self._new_frame.clear()
            try:
                await asyncio.wait_for(self._new_frame.wait(), max(0, min(still_at, give_up) - _now()))
                still_at = _now() + STILL
            except TimeoutError:
                before, packets = packets, await self._packets()
                if packets == before or _now() >= give_up:
                    return
                still_at = _now() + STILL  # a frame is on its way, on a poor line

    async def _packets(self) -> int:
        """How many packets of the video have come."""
        stats = [await receiver.getStats() for receiver in self._peer.getReceivers()]
        return sum(
            s.packetsReceived
            for report in stats
            for s in report.values()
            if s.type == "inbound-rtp" and s.kind == "video"
        )

    async def _look(self, answering: bool = False) -> str | None:
        """The newest frame as an event, if it shows something new, or the same more sharply."""
        seen = self._newest
        if seen is None:
            return None
        now = spots(seen.frame)
        self._full_range = self._full_range or min(now) < BLACK or max(now) > WHITE
        changed = len(now) != len(self._spots) or any(
            abs(a - b) >= CHANGED for a, b in zip(now, self._spots, strict=True)
        )
        if changed:
            self._changed_at, self._settled = _now(), False
        elif not self._settled and (answering or _now() - self._changed_at >= SETTLES):
            self._settled = _now() - self._changed_at >= SETTLES
        else:
            return None
        picture = await asyncio.to_thread(jpeg, seen.frame, self._full_range)
        if picture == self._shown:
            return None
        self._shown, self._spots = picture, now
        return json.dumps({"type": "input_image_buffer.append", "image": picture})


async def _addresses(host: str) -> list[str]:
    """Of this machine, as its client knows it. In a container or at a cloud provider, it doesn't know them itself."""
    try:
        async with asyncio.timeout(LOOK_UP):
            found = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_DGRAM)
    except (OSError, UnicodeError, TimeoutError):
        return []
    addresses = dict.fromkeys(address[0] for *_, address in found)
    return [address for address in addresses if not ip_address(address.partition("%")[0]).is_loopback]


def _also_at(addresses: list[str], port: int, answer: str) -> str:
    """The answer with more places where the client can try to reach us."""
    more = "".join(
        f"a=candidate:{host_foundation('host', 'udp', address)} 1 udp {NAMED} {address} {port} typ host\r\n"
        for address in addresses
        if f" {address} {port} " not in answer
    )
    return answer.replace("a=end-of-candidates", more + "a=end-of-candidates")


def _tuned(answer: str) -> str:
    """Browsers begin with 0.3 Mbit a second and rarely find out that the line takes more, because a screen that stands
    still needs so little. Then the first picture after each change comes late. This is where Chromium begins; it soon
    sends less if the line is slower."""
    lines = []
    for line in answer.splitlines(keepends=True):
        lines.append(line)
        if line.startswith("a=rtpmap:") and "VP8/" in line:
            codec = line.removeprefix("a=rtpmap:").split()[0]
            lines.append(f"a=fmtp:{codec} x-google-start-bitrate={START_KBITS}\r\n")
        if (
            line.startswith("a=rtpmap:") and "opus/" in line
        ):  # without this, browsers don't keep sound to send it again
            lines.append(f"a=rtcp-fb:{line.removeprefix('a=rtpmap:').split()[0]} nack\r\n")
    return "".join(lines)


def _is_no_help(line: str) -> bool:
    """Browsers hide a page's own addresses behind made-up names. Looking for those takes 2 seconds, and is of no use:
    the browser reaches out to us, and that shows where it is. So there is also no end to where it may come from."""
    hidden = line.startswith("a=candidate:") and ".local " in line
    return hidden or line.startswith("a=end-of-candidates")


def _listed(urls: str | list[str]) -> list[str]:
    return [urls] if isinstance(urls, str) else urls


def _now() -> float:
    return asyncio.get_running_loop().time()


async def _next(track):
    try:
        return await track.recv()
    except MediaStreamError:
        return None


def _heard(pcm: bytes) -> str:
    return json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()})
