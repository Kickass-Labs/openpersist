"""The same connection over WebRTC, for programs on poor lines. The other end is server/rtc.py.

A `Line` looks like a WebSocket to the session that uses it. Sound and what is watched leave it as real sound and video;
everything else goes over a data channel.
"""

import asyncio
import base64
import json
import time
from collections import deque
from contextlib import asynccontextmanager
from fractions import Fraction

import av
import httpx
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.codecs import vpx
from aiortc.mediastreams import MediaStreamError, MediaStreamTrack
from av.video.frame import PictureType
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed, ConnectionClosedError, InvalidStatus
from websockets.frames import Close
from websockets.http11 import Response

from openpersist.peers import improve, shut
from openpersist.pictures import read, smaller, spots

TO_CONNECT = 6  # seconds until a WebSocket is used instead
LISTEN = 0.5  # seconds between looks at whether the line is alive. The server shows it every second
LOST = 7  # looks in a row without a sign of life
VIDEO_CLOCK = 90_000  # ticks a second in packets of video
SOUND = 0.02  # seconds of sound in one packet
HURRY = 4  # times as fast as it was spoken: how fast sound is sent that came all at once
LATE = 0.1  # seconds that sound may catch up at once
TAIL = 0.1  # seconds that the last sound may still be on its way
AT_ONCE = 180_000  # letters of pictures in one event; the data channel takes 256 KB
START_BITS, LEAST_BITS, MOST_BITS = 1_500_000, 800_000, 4_000_000  # a second, of video
PACE, LEAST_PACE = 2.5, 1_000_000  # times that bitrate, and bits a second: how fast one picture may leave
MOST_PACE = 100_000_000  # on a line that has shown that it takes more
PROBE_AGAIN = 30  # seconds until that is tried again on one that didn't
BURST = 0.02  # seconds of that at once
SMALL = 300  # bytes; sound doesn't wait
CALM = 5  # seconds without a lost picture after which the bitrate may be what it was
VIDEO_FIRST = 1  # second to get the video through before pictures are sent instead
ANOTHER = 0.15  # share of the screen that must be new for it to count as another one
STOOD = 0.3  # seconds without a change before that
STILL = 1  # second without a change after which the same picture is repeated less often
REPEAT = 0.5  # seconds between two repeats then


class NoCall(OSError):
    """WebRTC could not connect, though a WebSocket still may."""


@asynccontextmanager
async def call(address: str, headers: dict[str, str], rate: int, timeout: float, proxied: bool = True):
    """`address` is that of a session for a WebSocket. `rate` is the sample rate of the sound to come."""
    line = Line(rate)
    try:
        await line._connect(
            address.replace("ws", "http", 1).replace("/realtime", "/realtime/calls", 1),
            headers,
            timeout,
            proxied,
        )
        yield line
    finally:
        await line.close()


class Line:
    def __init__(self, rate: int):
        self._sound, self._film = _Sound(rate), _Film()
        self._peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self._channel = self._peer.createDataChannel("oai-events", protocol="openpersist")
        self._peer.addTransceiver(self._sound, direction="sendonly")
        self._video = self._peer.addTransceiver(self._film, direction="sendonly").sender
        self._encoder = self._video._RTCRtpSender__encoder = _Encoder()  # aiortc has no other way to say how
        self._pacer: _Pacer | None = None
        self._inbox: asyncio.Queue[str | None] = asyncio.Queue()
        self._opened, self._why = asyncio.Event(), None
        self._silent, self._alive = 0, None
        self.filmed = False  # whether the server sees the video. Until then, it gets pictures
        self._frames, self._arrived = 0, asyncio.Event()
        self._arrived.set()
        self._channel.on("open", self._opened.set)
        self._channel.on("message", self._take)
        self._channel.on("close", self._end)
        self._peer.on("connectionstatechange", self._check_state)

    async def _connect(self, address: str, headers: dict[str, str], timeout: float, proxied: bool) -> None:
        offer = await self._offer()
        try:
            async with httpx.AsyncClient(timeout=timeout, trust_env=proxied) as http:
                answer = await http.post(
                    address, content=offer, headers=headers | {"Content-Type": "application/sdp"}
                )
        except httpx.HTTPError as e:
            raise ConnectionError(f"no answer from the server: {e!r}") from e
        if answer.status_code == 501 or answer.text == "not found\n":
            raise NoCall(answer.text.strip())
        if answer.status_code != 201:
            head = Headers(answer.headers.multi_items())
            raise InvalidStatus(Response(answer.status_code, answer.reason_phrase, head, answer.content))
        await self._set_answer(answer.text)
        try:
            await asyncio.wait_for(self._opened.wait(), TO_CONNECT)
        except TimeoutError:
            raise NoCall("WebRTC could not connect") from None
        if self._why:
            raise NoCall("WebRTC could not connect")
        self._began = time.perf_counter()

    async def _offer(self) -> str:
        await self._peer.setLocalDescription(await self._peer.createOffer())
        improve(self._peer)
        return self._peer.localDescription.sdp

    async def _set_answer(self, sdp: str) -> None:
        await self._peer.setRemoteDescription(RTCSessionDescription(sdp, "answer"))
        transport = self._video.transport  # only now is it the one that all share
        self._pacer = _Pacer(transport._send_rtp, self._encoder, self._video._ssrc)
        transport._send_rtp = self._pacer.send

    # What a session uses

    async def send(self, text: str) -> None:
        event = json.loads(text)
        match event["type"]:
            case "input_audio_buffer.append":
                self._check()
                return self._sound.add(base64.b64decode(event["audio"]))
            case "input_audio_buffer.commit" | "response.create":  # not before all that was said is there
                await self._sound.sent()
            case "input_image_buffer.append":
                self._frames += 1
                self._arrived.clear()
                event["event_id"] = f"frame_{self._frames}"
                text = json.dumps(event)
            case "conversation.item.create":
                self._film.changes()  # maybe a result, after which the server waits for a new frame
        await self._pass(text, event)

    async def film(self, picture: bytes, taken: float) -> None:
        """The next frame of what is watched. `taken` is when it was, by `time.perf_counter`: on Windows,
        `time.monotonic` moves in steps of 16 ms before Python 3.13, and a change could then fall into the same step."""
        self._check()
        await self._film.add(picture, taken)

    def frame_after(self, taken: float) -> dict:
        """Tells the server which frames are not older than this, in the words of rtc.py there."""
        if self._pacer is None or self._pacer.ahead is None:
            return {}
        return {"frame_after": {"rtp": (int(taken * VIDEO_CLOCK) + self._pacer.ahead) % 2**32}}

    @property
    def lacks_a_picture(self) -> bool:
        """Whether to send one until the server sees the video. At first, it would only be in the way of that."""
        return self._arrived.is_set() and time.perf_counter() - self._began > VIDEO_FIRST

    async def ping(self):
        """What it returns can be awaited. Unlike pictures over a WebSocket, video needs no waiting."""
        return asyncio.sleep(0)

    async def recv(self) -> str:
        if (text := await self._inbox.get()) is None:
            self._inbox.put_nowait(None)
            raise self._why
        return text

    async def __aiter__(self):
        try:
            while True:
                yield await self.recv()
        except ConnectionClosed as e:
            if e.rcvd and e.rcvd.code not in (1000, 1001):
                raise

    async def close(self) -> None:
        self._end()
        if self._alive:
            self._alive.cancel()
        await shut(self._peer)

    # Inside

    def _check(self) -> None:
        if self._why:
            raise self._why

    async def _pass(self, text: str, event: dict) -> None:
        if len(text) > AT_ONCE:
            await asyncio.to_thread(_shrink, event)
            text = json.dumps(event)
        self._check()
        try:
            self._channel.send(text)
        except ValueError:
            raise ValueError("this is too large for WebRTC; use a WebSocket") from None

    def _end(self, code: int = 1006, reason: str = "") -> None:
        if self._why:
            return
        self._why = ConnectionClosedError(None if code == 1006 else Close(code, reason), None)
        self._inbox.put_nowait(None)
        self._opened.set()
        self._arrived.set()
        self._sound.stop()
        self._film.stop()

    def _check_state(self) -> None:
        if self._peer.connectionState in ("failed", "closed"):
            self._end()

    def _take(self, text: str) -> None:
        event = json.loads(text)
        self._silent = 0
        match event["type"]:
            case "session.alive":
                self._alive = self._alive or asyncio.create_task(self._listen())
                if self._pacer:
                    self._pacer.learn(event.get("line_bits") or 0)
                return
            case "session.closed":
                return self._end(event["code"], event["reason"])
            case "input_image_buffer.video_started":
                self.filmed = True
                self._arrived.set()
            case "input_image_buffer.appended" if event.get("client_event_id") == f"frame_{self._frames}":
                self._arrived.set()
        self._inbox.put_nowait(text)

    async def _listen(self) -> None:
        """Counts looks and not time, so that a program that was busy for a while doesn't take that for silence."""
        while self._silent < LOST:
            await asyncio.sleep(LISTEN)
            self._silent += 1
        self._end()


class _Sound(MediaStreamTrack):
    """What is said, as fast as it was spoken. What came all at once, such as a recording, goes faster."""

    kind = "audio"

    def __init__(self, rate: int):
        super().__init__()
        self._rate, self._size = rate, int(rate * SOUND) * 2
        self._waiting, self._more = bytearray(), asyncio.Event()
        self._came, self._left = 0, 0  # bytes so far
        self._next = 0.0

    def add(self, pcm: bytes) -> None:
        self._waiting += pcm
        self._came += len(pcm)
        self._more.set()

    async def sent(self) -> None:
        """Waits until all that came so far is on its way, though more may follow."""
        until = self._came
        if self._left >= until:
            return
        while self._left < until and self.readyState == "live":
            before = self._came
            await asyncio.sleep(SOUND)
            if self._came == before and len(self._waiting) < self._size:
                self.add(bytes(self._size - len(self._waiting)))  # the end of it fills no packet
        await asyncio.sleep(TAIL)

    async def recv(self) -> av.AudioFrame:
        while len(self._waiting) < self._size:
            self._more.clear()
            await self._more.wait()
            if self.readyState != "live":
                raise MediaStreamError
        now = time.perf_counter()
        # Timers that wake up late must not add up, or the other end hears ever later that someone has stopped speaking.
        self._next = max(self._next, now - LATE)
        await asyncio.sleep(max(0, self._next - now))
        self._next += SOUND / (HURRY if len(self._waiting) > self._size else 1)
        frame = av.AudioFrame(format="s16", layout="mono", samples=self._size // 2)
        frame.planes[0].update(bytes(self._waiting[: self._size]))
        frame.sample_rate, frame.time_base = self._rate, Fraction(1, self._rate)
        frame.pts = self._left // 2
        del self._waiting[: self._size]
        self._left += self._size
        return frame

    def stop(self) -> None:
        super().stop()
        self._more.set()


class _Film(MediaStreamTrack):
    """What is watched. Only the newest picture counts, and it says when it was taken."""

    kind = "video"

    def __init__(self):
        super().__init__()
        self._waiting: deque[av.VideoFrame] = deque(maxlen=1)
        self._more, self._last = asyncio.Event(), 0
        self._picture, self._frame = b"", None
        self._changed_at, self._added_at = 0.0, 0.0

    def changes(self) -> None:
        self._changed_at = time.perf_counter()

    async def add(self, picture: bytes, taken: float) -> None:
        if picture != self._picture:
            self._frame = await asyncio.to_thread(read, picture)
            self._picture = picture
            self.changes()
        elif taken - self._changed_at > STILL and taken - self._added_at < REPEAT:
            return
        self._added_at = taken
        self._waiting.append((self._frame, taken))
        self._more.set()

    async def recv(self) -> av.VideoFrame:
        while not self._waiting:
            self._more.clear()
            await self._more.wait()
            if self.readyState != "live":
                raise MediaStreamError
        frame, taken = self._waiting.popleft()
        self._last = max(self._last + 1, int(taken * VIDEO_CLOCK))
        frame.pts, frame.time_base = self._last, Fraction(1, VIDEO_CLOCK)
        return frame

    def stop(self) -> None:
        super().stop()
        self._more.set()


def _shrink(event: dict) -> None:
    """Makes the pictures in it fit through a data channel."""
    if event["type"] == "input_image_buffer.append":
        places = [(event, "image")]
    else:
        content = event.get("item", {}).get("content") or []
        places = [(part, "image_url") for part in content if part["type"] == "input_image"]
    for place, name in places:
        if place[name].startswith("data:"):
            place[name] = smaller(place[name], AT_ONCE // len(places))


class _Pacer:
    """Lets a whole picture out bit by bit. A slow line would lose most of it if it came all at once."""

    def __init__(self, send, encoder: "_Encoder", ssrc: int):
        self._send, self._encoder, self._ssrc, self._next = send, encoder, ssrc.to_bytes(4), 0.0
        self.ahead: int | None = None  # of the time in the packets, compared with that of the frames
        self._proven = 0.0  # bits a second that the line has shown to take
        self._most, self._most_until = MOST_PACE, 0.0  # what it did not take, and how long that is believed
        self._losses, self._used = 0, float("inf")  # the lowest pace since the last report

    @property
    def pace(self) -> float:
        return max(LEAST_PACE, PACE * self._encoder.bits, self._proven)

    def learn(self, bits: int) -> None:
        """What the server measured of the last pictures. The pace doubles as long as the line keeps up with it."""
        now, used = time.perf_counter(), self._used
        self._used = float("inf")
        if self._encoder.losses != self._losses:
            self._losses, self._proven = self._encoder.losses, 0.0
            self._most, self._most_until = 0.0, now + PROBE_AGAIN
        elif bits:
            if now >= self._most_until:
                self._most = MOST_PACE
            if bits < 0.7 * used:
                self._most, self._most_until = 0.9 * bits, now + PROBE_AGAIN
                self._proven = self._most
            else:
                self._proven = min(2 * used, self._most)

    async def send(self, packet: bytes) -> None:
        if self.ahead is None and packet[8:12] == self._ssrc and self._encoder.at is not None:
            self.ahead = int.from_bytes(packet[4:8]) - self._encoder.at
        if len(packet) > SMALL:
            now = time.perf_counter()
            self._used = min(self._used, self.pace)
            self._next = max(self._next, now - BURST) + len(packet) * 8 / self.pace
            await asyncio.sleep(max(0, self._next - now))
        await self._send(packet)


class _Encoder(vpx.Vp8Encoder):
    """For screens. aiortc's own is meant for faces: it starts again with a whole picture whenever the bitrate changes,
    and goes on sharpening a picture that stands still. On a slow line, that leaves no room for what is new."""

    bits, most = START_BITS, MOST_BITS
    _whole_at, _not_before = 0.0, 0.0
    losses = 0  # pictures that did not arrive
    _last, _spots, _moved_at = None, b"", 0.0
    at: int | None = None  # the time of the newest frame

    def encode(self, frame, *, config, force_keyframe: bool = False) -> tuple[list[bytes], int]:
        now = time.perf_counter()
        size = (self.codec.width, self.codec.height) if self.codec else None
        whole = size != (frame.width, frame.height) or self._is_another(frame)
        if force_keyframe and now >= self._not_before:
            # A picture was lost, so the line can't take that much. The next would be lost as well, and so on.
            self.losses += 1
            self.most = max(LEAST_BITS, self.bits * 0.6 if now - self._whole_at < CALM else MOST_BITS)
            whole = True
        self.bits = max(LEAST_BITS / 2, min(config.target_bitrate or START_BITS, self.most))
        if whole:
            self._begin(frame)
        frame.pict_type = PictureType.NONE
        data = b"".join(bytes(packet) for packet in self.codec.encode(frame))
        if whole:
            self._whole_at = now
            self._not_before = now + 0.5 + 3 * len(data) * 8 / self.bits  # until it must be there
        parts = self._packetize(data, max_payload_size=config.max_payload_size, picture_id=self.picture_id)
        self.picture_id = (self.picture_id + 1) % (1 << 15)
        self.at = frame.pts
        return parts, frame.pts  # which counts in 90,000ths of a second, as video does

    def _is_another(self, frame: av.VideoFrame) -> bool:
        """Whether a screen that stood still shows something else. The encoder doesn't see that itself, and would spend
        twice as much on it as on a whole picture. A film changes all the time, and is left to the encoder."""
        if frame is self._last:
            return False
        before, self._last, self._spots = self._spots, frame, spots(frame)
        new = sum(abs(a - b) > 4 for a, b in zip(before, self._spots, strict=False))
        stood, self._moved_at = time.perf_counter() - self._moved_at > STOOD, time.perf_counter()
        return stood and new > ANOTHER * len(self._spots)

    def _begin(self, frame: av.VideoFrame) -> None:
        self.codec = av.CodecContext.create("libvpx", "w")
        self.codec.width, self.codec.height, self.codec.pix_fmt = frame.width, frame.height, "yuv420p"
        self.codec.time_base, self.codec.framerate = Fraction(1, VIDEO_CLOCK), 10
        self.codec.bit_rate, self.codec.gop_size = round(self.bits), 1_000_000
        self.codec.qmin, self.codec.qmax = 20, 50  # sharper takes much more, and is not easier to read
        self.codec.options = {
            "bufsize": str(round(self.bits)),
            "minrate": str(round(self.bits)),
            "maxrate": str(round(self.bits)),
            "cpu-used": "-6",
            "deadline": "realtime",
            "lag-in-frames": "0",
            "undershoot-pct": "100",
            "overshoot-pct": "15",
        }
        self.codec.thread_count = 2
