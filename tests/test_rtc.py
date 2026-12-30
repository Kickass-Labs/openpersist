"""Sessions over WebRTC, with a scripted model. The client here is aiortc; tests/test_web.py uses a real browser."""

import asyncio
import base64
import io
import json
import socket
import time
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from fractions import Fraction
from urllib.parse import urlsplit

import av
from aiortc import (
    RTCConfiguration,
    RTCPeerConnection,
    RTCRtpReceiver,
    RTCSessionDescription,
    VideoStreamTrack,
)
from aiortc.rate import BandwidthUsage
from PIL import Image
from service import serving
from test_conversation import Talker, kinds, press, sound
from websockets.asyncio.client import connect

from openpersist.server import rtc
from openpersist.server.app import CALLS
from openpersist.server.door import Door


def post(url, body, method="POST", **headers):
    """The status, the headers and the text of the answer."""
    address = url.replace("ws", "http", 1).replace("/v1/realtime", CALLS)
    request = urllib.request.Request(address, body, headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=10) as answer:
            return answer.status, answer.headers, answer.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read().decode()


class Client:
    def __init__(self, channel):
        self.channel, self.inbox, self.passed = channel, asyncio.Queue(), set()
        channel.on("message", lambda text: self.inbox.put_nowait(json.loads(text)))

    def send(self, type, **fields):
        self.channel.send(json.dumps({"type": type, **fields}))

    async def until(self, type):
        while True:
            event = await asyncio.wait_for(self.inbox.get(), 30)
            self.passed.add(event["type"])
            if event["type"] == type:
                return event


@asynccontextmanager
async def calling(url, *tracks, key="", session="", host=""):
    peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    client = Client(peer.createDataChannel("oai-events"))
    for track in tracks:
        peer.addTrack(track)
    await peer.setLocalDescription(await peer.createOffer())
    offer = peer.localDescription.sdp.encode()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    headers |= {"Host": host} if host else {}
    url += f"&session={session}" if session else ""
    status, _, answer = await asyncio.to_thread(post, url, offer, **headers)
    assert status == 201, answer
    client.places = {
        tuple(line.split()[4:6]) for line in answer.splitlines() if line.startswith("a=candidate:")
    }
    await peer.setRemoteDescription(RTCSessionDescription(answer, "answer"))
    try:
        yield client
    finally:
        await peer.close()


class Wall(VideoStreamTrack):
    """A wall in one shade of grey, painted again when `shade` changes."""

    shade = 40

    async def recv(self):
        pts, time_base = await self.next_timestamp()
        frame = av.VideoFrame(320, 240, "gray")
        frame.planes[0].update(bytes([self.shade]) * frame.planes[0].buffer_size)
        frame = frame.reformat(format="yuv420p")
        frame.pts, frame.time_base = pts, time_base
        return frame


class Voice(VideoStreamTrack):
    """One second of loud sound, and then silence."""

    kind = "audio"

    def __init__(self):
        super().__init__()
        self.at, self.pcm = 0, sound(1) + sound(30, loud=False)

    async def recv(self):
        await asyncio.sleep(0.02)
        frame = av.AudioFrame("s16", "mono", 480)
        frame.planes[0].update(self.pcm[self.at * 2 : self.at * 2 + 960])
        frame.sample_rate, frame.time_base, frame.pts = 24_000, Fraction(1, 24_000), self.at
        self.at += 480
        return frame


def shade(picture):
    """How bright the middle of a picture in a prompt is."""
    data = base64.b64decode(picture["image_url"]["url"].partition(",")[2])
    image = Image.open(io.BytesIO(data)).convert("L")
    return image.getpixel((image.width // 2, image.height // 2))


HI = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}]}
TOOL = {
    "type": "function",
    "name": "press",
    "parameters": {"type": "object", "properties": {"button": {"type": "string"}}, "required": ["button"]},
}


async def test_it_sees_hears_and_acts_and_sees_what_that_changed(store, entry):
    engine, (door, key) = Talker([press("Export")], ["Done."]), entry
    wall = Wall()
    async with (
        serving(engine, store=store, door=door) as url,
        calling(url, wall, Voice(), key=key) as client,
    ):
        await client.until("session.created")
        client.send(
            "session.update",
            session={"tools": [TOOL], "audio": {"input": {"format": {"type": "audio/pcmu"}}}},
        )
        await client.until("session.updated")
        call = await client.until("response.function_call_arguments.done")
        await client.until("response.done")
        wall.shade = 200
        item = {"type": "function_call_output", "call_id": call["call_id"], "output": "ok"}
        client.send("conversation.item.create", item=item)
        client.send("response.create")
        assert (await client.until("response.output_text.done"))["text"] == "Done."
    assert set(kinds(engine.prompts[0][-1])) == {"image_url", "input_audio", "text"}
    assert abs(shade(engine.prompts[0][-1]["content"][0]) - 40) < 20
    assert abs(shade(engine.prompts[1][-1]["content"][0]) - 200) < 20


async def test_a_session_moves_between_the_two_ways(store, entry):
    engine, (door, key) = Talker(["Hello."], ["Still here."], ["Here too."]), entry
    async with serving(engine, store=store, door=door) as url, calling(url, key=key) as client:
        id = (await client.until("session.created"))["session"]["id"]
        client.send("conversation.item.create", item=HI)
        client.send("response.create")
        await client.until("response.done")
        # The first connection is still open, and is told why it ends.
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        async with connect(f"{url}&session={id}", additional_headers=headers) as socket:
            assert json.loads(await socket.recv())["session"]["id"] == id
            assert (await client.until("session.closed"))["code"] == 4001
            async with calling(url, key=key, session=id) as again:
                assert (await again.until("session.created"))["session"]["id"] == id
                again.send("conversation.item.create", item=HI)
                again.send("response.create")
                await again.until("response.done")
                await socket.wait_closed()
                assert socket.close_code == 4001
    assert [m["role"] for m in engine.prompts[1]] == ["user", "assistant", "user"]


async def test_the_server_says_goodbye(store):
    async with serving(Talker(), store=store) as url:
        opened = calling(url)
        client = await opened.__aenter__()
        await client.until("session.created")
    assert (await client.until("session.closed"))["code"] == 1001
    await opened.__aexit__(None, None, None)


async def test_a_place_is_free_again_after_the_client_left(store):
    async with serving(Talker(), store=store, max_sessions=1) as url:
        for _ in range(3):
            async with calling(url) as client:
                await client.until("session.created")
                assert (await asyncio.to_thread(post, url, b"x"))[0] == 503
            await asyncio.sleep(0.3)


async def test_what_is_refused(store):
    page = {"Origin": "https://page.example"}
    async with serving(Talker(), store=store, origins=["https://good.example"]) as url:

        async def ask(url, body=b"nonsense", **more):
            return await asyncio.to_thread(post, url, body, **more)

        assert (await ask(url))[0] == 400
        assert (await ask(url.replace("test", "other")))[0] == 404
        assert (await ask(f"{url}&app=browser"))[0] == 404
        assert (await ask(f"{url}&session=unknown"))[0] == 404
        assert (await ask(url, None, method="GET"))[0] == 405
        status, headers, text = await ask(url, **page)
        assert (status, headers["Access-Control-Allow-Origin"]) == (
            403,
            page["Origin"],
        ) and "docs/web.md" in text
        status, headers, _ = await ask(
            url, None, method="OPTIONS", **page, **{"Access-Control-Request-Headers": "authorization"}
        )
        assert status == 204 and headers["Access-Control-Allow-Headers"] == "authorization"
        assert (await ask(url, Origin="https://good.example"))[0] == 400  # it got as far as the offer


async def test_the_server_that_helps_is_asked_for_each_time(store, monkeypatch):
    """A relay only lets in those that the service wrote to, so it writes to where the client says it is."""
    seen = []

    class Helped(Door):
        async def ice(self):
            return '[{"urls": ["turn:127.0.0.1:9?transport=tcp"], "username": "u", "credential": "p"}]'

    async def guess(self, candidate):
        seen.append(candidate.ip)

    monkeypatch.setattr(RTCPeerConnection, "addIceCandidate", guess)
    async with serving(Talker(["Hi"]), store=store, door=Helped()) as url, calling(url) as client:
        await client.until("session.created")  # the relay doesn't answer, but here there is a direct way
    assert seen == ["127.0.0.1"]


async def test_without_the_package_it_says_so(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.app.rtc", None)
    async with serving(Talker(), store=store) as url:
        status, _, text = await asyncio.to_thread(post, url, b"x")
        assert status == 501 and "WebSocket" in text


async def test_a_picture_that_only_got_sharper_is_shown_once_more():
    call = rtc.Call(True, [])

    def seen(shade, spot):
        frame = av.VideoFrame(1280, 720, "gray")
        frame.planes[0].update(bytes([shade]) * frame.planes[0].buffer_size)
        rows = bytearray(frame.planes[0])
        rows[:3] = bytes([spot]) * 3
        frame.planes[0].update(bytes(rows))
        now = asyncio.get_running_loop().time()
        return rtc.Seen(frame.reformat(format="yuv420p"), now, now)

    call._newest = seen(40, 0)
    assert await call._look()
    call._newest = seen(41, 90)
    assert await call._look() is None  # it may still be changing
    assert await call._look(answering=True)  # but an answer gets the best there is
    call._newest = seen(42, 200)
    call._changed_at -= rtc.SETTLES
    assert await call._look()
    call._newest = seen(41, 120)
    assert await call._look() is None and await call._look(answering=True) is None
    await call.finish()


async def test_all_sessions_share_one_udp_port(store):
    """So that one port is all that a firewall has to let in. It has the number of the service's own."""
    engine = Talker(*[["Yes."] for _ in range(4)])
    async with serving(engine, store=store, max_sessions=3) as url:
        port = urlsplit(url).port
        async with calling(url) as first, calling(url) as second:
            for client in (first, second):
                assert client.places and {number for _, number in client.places} == {str(port)}
                await ask(client)
        async with calling(url) as third:
            await ask(third)


async def test_another_program_may_have_the_udp_port(store):
    async with serving(Talker(["Yes."]), store=store) as url:
        port = urlsplit(url).port
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as other:
            other.bind(("0.0.0.0", port))
            async with calling(url) as client:
                await ask(client)


async def test_the_answer_names_the_address_that_the_client_used(store):
    """At a cloud provider or in a container, a machine doesn't know its own public address, but its clients do."""
    async with serving(Talker(["Yes."], ["Yes."]), store=store) as url:
        async with calling(url, host="203.0.113.7:443") as client:
            assert ("203.0.113.7", str(urlsplit(url).port)) in client.places
            await ask(client)
        async with calling(url, host="nobody.invalid") as client:
            await ask(client)


async def ask(client):
    await client.until("session.created")
    client.send("conversation.item.create", item=HI)
    client.send("response.create")
    assert (await client.until("response.done"))["response"]["status"] == "completed"


async def test_a_client_can_name_the_first_frame_that_counts(store, monkeypatch):
    """Guessing it from when things came needs a margin, which is most of the time that an answer takes."""
    monkeypatch.setattr(rtc, "MARGIN", 1.4)  # so that a guess would take that long
    engine, wall = Talker([press("Export")], ["Done."], [press("Export")], ["Done."]), Wall()
    async with serving(engine, store=store) as url, calling(url, wall) as client:
        await client.until("session.created")
        client.send("session.update", session={"tools": [TOOL]})
        if "input_image_buffer.video_started" not in client.passed:  # it may come before the session
            await client.until("input_image_buffer.video_started")
        await asyncio.sleep(2.5)  # for a report that says what time it is in the video
        for its_clock_is_right in (False, True):
            client.send("conversation.item.create", item=HI)
            client.send("response.create")
            call = await client.until("response.function_call_arguments.done")
            await client.until("response.done")
            item = {"type": "function_call_output", "call_id": call["call_id"], "output": "ok"}
            client.send("conversation.item.create", item=item)
            began = time.monotonic()
            now = time.time() * 1000 if its_clock_is_right else 0
            client.send("response.create", frame_after={"ms": now + 100})
            await client.until("response.done")
            took = time.monotonic() - began
            assert (
                0.05 < took < 0.6 if its_clock_is_right else took > 1
            )  # one that is far off is not believed


async def test_it_ends_though_aiortc_was_stopped_while_it_closed():
    call, other = rtc.Call(False, []), RTCPeerConnection()
    other.createDataChannel("oai-events")
    await other.setLocalDescription(await other.createOffer())
    await call.answer(other.localDescription.sdp)
    closing = asyncio.create_task(call._peer.close())
    await asyncio.sleep(0)
    closing.cancel()
    await asyncio.wait({closing})
    assert closing.cancelled()
    await asyncio.wait_for(call.finish(), 5)
    await other.close()


async def test_lost_packets_are_not_asked_for_many_times_over(monkeypatch):
    asked = []

    async def ask(self, ssrc, lost):
        asked.append(lost)

    monkeypatch.setattr(RTCRtpReceiver, "_send_rtcp_nack", ask)
    call = rtc.Call(False, [])
    call._peer.addTransceiver("video", direction="recvonly")
    receiver = call._peer.getReceivers()[0]
    receiver._track = Wall()
    call._listen_for_reports()
    await receiver._send_rtcp_nack(1, [5])
    await receiver._send_rtcp_nack(1, [5, 7])
    assert asked == [[5], [7]]
    await asyncio.sleep(rtc.ASK_AGAIN)
    await receiver._send_rtcp_nack(1, [5, 7])
    assert asked[2:] == [[5, 7]]
    await call.finish()


def test_a_still_screen_does_not_slow_down_what_comes_next():
    rate = rtc._Rate()
    for now in range(0, 10_000, 500):
        assert rate.update(BandwidthUsage.NORMAL, 20_000, now) == rtc.MOST_BITS
    for now in range(10_000, 13_000, 20):
        slow = rate.update(BandwidthUsage.OVERUSING, 900_000, now)
    assert slow < 1_000_000
    for now in range(13_000, 60_000, 500):
        rate.update(BandwidthUsage.NORMAL, 20_000, now)
    assert rate.update(BandwidthUsage.NORMAL, 20_000, 60_000) == rtc.MOST_BITS


def test_the_packets_of_a_picture_say_how_fast_the_line_is():
    trains = rtc.Trains()
    for i in range(50):  # 1,000 bytes each millisecond
        trains.add(1, 1_000, i / 1_000)
    trains.add(2, 1_000, 1)  # too small to tell
    trains.add(2, 1_000, 1)
    assert trains.bits() == 8_000_000
    assert trains.bits() == 0
