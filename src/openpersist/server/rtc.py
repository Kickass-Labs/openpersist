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
from dataclasses import dataclass
from fractions import Fraction

import av
from aiortc import RTCConfiguration, RTCIceCandidate, RTCIceServer, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from websockets.exceptions import ConnectionClosedError

log = logging.getLogger(__name__)

RATE = 24_000  # what a session expects unless it is told otherwise
SOUND_MS = 100  # of sound in one event
LOOK_EVERY = 0.5  # seconds between looks at the video
SETTLES = (
    1  # second without a change until the picture is shown once more, because video sharpens after a change
)
CHANGED = 4  # of 255: how much brighter or darker a spot must be to count as a change, and not as noise
SPOTS = (80, 45)
# Video usually goes from 16 for black to 235 for white, but Chromium sends screens and canvases from 0 to 255, and
# says so only in an extension that aiortc doesn't read. Taken for the usual kind, light greys would turn white.
BLACK, WHITE = 13, 238
# A frame counts as taken after a result if it was taken this many seconds after the result came. The two travel
# separately, and a frame that was already on its way shows the screen as it was before.
MARGIN = 0.1
STILL = 1  # second without anything new after which the source is taken to have nothing new to show
WAIT_FOR_FRAME = 4  # seconds that an answer waits for a frame taken after the results
START_KBITS = 4_000
DRIFT = 0.0002  # how much faster or slower the other clock may run
MAX_WAITING = 2_000  # events that the session has not dealt with
GOODBYE = 1  # second for the last events to go out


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


def ice_servers(text: str) -> list[RTCIceServer]:
    """From JSON, written as browsers take it. Without any, a client must be able to reach this machine directly."""
    servers = json.loads(text) if text.strip() else []
    return [RTCIceServer(s["urls"], s.get("username"), s.get("credential")) for s in servers]


class Call:
    def __init__(self, hears: bool, servers: list[RTCIceServer]):
        self.asked = None  # set by the service, as on a WebSocket
        self._hears = hears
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
        self._result_came: float | None = None  # until the answer to it is asked for
        self._shown, self._spots = "", b""  # the last picture that the session was given
        self._full_range = False
        self._changed_at, self._settled = 0.0, True

    async def answer(self, offer: str, address: str = "") -> str:
        """Takes the client's description of the connection and returns ours. `address` is where the client is."""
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
        await self._peer.setLocalDescription(await self._peer.createAnswer())
        return _tuned(self._peer.localDescription.sdp)

    async def ready(self, timeout: float) -> bool:
        """Waits until events can go both ways. False if that never happens."""
        try:
            await asyncio.wait_for(self._ready.wait(), timeout)
        except TimeoutError:
            return False
        return not self._over.is_set()

    # What a session uses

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
                    yield json.dumps(
                        {"type": "input_audio_buffer.append", "audio": base64.b64encode(got).decode()}
                    )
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
        await self._peer.close()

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
        self._ready.set()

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
        if track.kind == "video":
            self._tasks.append(asyncio.create_task(self._look_often()))

    async def _hear(self, track) -> None:
        to_mono, kept = av.AudioResampler("s16", "mono", RATE), bytearray()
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
            case {"type": "response.create"}:
                await self._wait_for_fresh_frame()
                if picture := await self._look(answering=True):
                    yield picture
        yield message.text

    async def _wait_for_fresh_frame(self) -> None:
        """After a result, until there is a frame that was taken later. Otherwise the model could think that what it
        did changed nothing, and do it again."""
        came, self._result_came = self._result_came, None
        if came is None or self._newest is None:
            return
        after = came - self._behind + MARGIN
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
        spots = _spots(seen.frame)
        self._full_range = self._full_range or min(spots) < BLACK or max(spots) > WHITE
        changed = len(spots) != len(self._spots) or any(
            abs(a - b) >= CHANGED for a, b in zip(spots, self._spots, strict=True)
        )
        if changed:
            self._changed_at, self._settled = _now(), False
        elif not self._settled and (answering or _now() - self._changed_at >= SETTLES):
            self._settled = _now() - self._changed_at >= SETTLES
        else:
            return None
        picture = await asyncio.to_thread(_jpeg, seen.frame, self._full_range)
        if picture == self._shown:
            return None
        self._shown, self._spots = picture, spots
        return json.dumps({"type": "input_image_buffer.append", "image": picture})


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


def _spots(frame: av.VideoFrame) -> bytes:
    """How bright the picture is in each of a few thousand places."""
    width, height = SPOTS
    # Called the same on both sides, so that the numbers stay as they are.
    small = frame.reformat(
        width, height, interpolation="AREA", src_color_range="JPEG", dst_color_range="JPEG"
    )
    plane = small.planes[0]
    rows, line = memoryview(plane), plane.line_size
    return b"".join(rows[y * line : y * line + width] for y in range(height))


def _jpeg(frame: av.VideoFrame, full_range: bool = False) -> str:
    frame = frame.reformat(
        format="yuvj420p",
        src_colorspace="ITU709" if full_range else "ITU601",  # the two go together in Chromium
        dst_colorspace="ITU601",
        src_color_range="JPEG" if full_range else "MPEG",
        dst_color_range="JPEG",
    )
    frame.pts, frame.time_base = 0, Fraction(1, 25)
    encoder = av.CodecContext.create("mjpeg", "w")
    encoder.width, encoder.height, encoder.pix_fmt = frame.width, frame.height, "yuvj420p"
    encoder.time_base = frame.time_base
    encoder.options = {"qmin": "3", "qmax": "3"}
    data = b"".join(bytes(packet) for packet in [*encoder.encode(frame), *encoder.encode(None)])
    return f"data:image/jpeg;base64,{base64.b64encode(data).decode()}"
