"""The Python client over WebRTC, with a scripted model."""

import asyncio
import base64
import io
import os
import socket
import time
import wave
from asyncio import selector_events

import pytest
from aioice import ice
from aiortc import rtcsctptransport
from PIL import Image
from service import serving
from test_client import place
from test_conversation import FOREVER, RATE, Talker, press, sound
from test_rtc import shade

import openpersist
from openpersist.client import rtc
from openpersist.client import session as client
from openpersist.server import rtc as other_end


def wall(grey, size=(640, 480), kind="JPEG"):
    picture = Image.new("L", size, grey)
    picture.paste(255, (0, 0, 100, 100))  # as there is on most screens
    file = io.BytesIO()
    picture.convert("RGB").save(file, kind)
    return file.getvalue()


def call(url, **options):
    return openpersist.connect("test", server=place(url), transport="webrtc", **options)


def pictures(prompt):
    parts = [p for m in prompt if isinstance(m["content"], list) for p in m["content"]]
    return [p for p in parts if p["type"] == "image_url"]


@pytest.mark.parametrize("kind", ["JPEG", "PNG"])
async def test_the_model_sees_what_a_function_changed(store, kind):
    grey = 20

    def press(button: str):
        nonlocal grey
        grey += 40

    engine = Talker(*[press_next() for _ in range(5)], ["Done."])
    async with serving(engine, store=store) as url, call(url, tools=[press]) as live:
        live.watch(lambda: wall(grey, kind=kind))
        while not live._socket.filmed:
            await asyncio.sleep(0.01)
        assert await live.ask("Press it five times") == "Done."
        assert live.transport == "webrtc" and live._socket.filmed
    seen = [shade(pictures(prompt)[-1]) for prompt in engine.prompts]
    assert all(abs(shown - (20 + 40 * i)) < 5 for i, shown in enumerate(seen)), seen


def press_next():
    return [press("Next")]


@pytest.mark.parametrize("transport", ["websocket", "webrtc"])
async def test_what_was_said_is_all_there_before_the_answer(store, transport):
    """Over WebRTC, the sound and the request for an answer travel separately."""
    engine = Talker(["I heard you."], ["Twice."])
    async with (
        serving(engine, store=store) as url,
        openpersist.connect("test", server=place(url), pause=None, transport=transport) as live,
    ):
        for length, reply in ((3.01, "I heard you."), (0.95, "Twice.")):
            await live.hear(sound(length))
            await live.answer()
            async for event in live:
                assert event["type"] != "error", event
                if event["type"] == "response.output_text.done":
                    assert event["text"] == reply
                    break
    for prompt, length in zip(engine.prompts, (3.01, 0.95), strict=True):
        [part] = [p for p in prompt[-1]["content"] if p["type"] == "input_audio"]
        assert seconds(part) == pytest.approx(length, abs=0.12)


async def test_lost_sound_is_sent_again(store):
    engine = Talker(["I heard you."])
    async with serving(engine, store=store) as url, call(url, rate=RATE, pause=None) as live:
        transport, once = live._socket._video.transport, set()
        send, ours = transport._send_rtp, live._socket._peer.getSenders()[0]._ssrc.to_bytes(4)

        async def lose_some(packet):
            number = int.from_bytes(packet[2:4])
            if packet[8:12] == ours and number % 5 == 0 and number not in once:
                return once.add(number)
            await send(packet)

        transport._send_rtp = lose_some
        await live.hear(sound(3))
        assert await live.ask("What did I say?") == "I heard you."
    assert len(once) > 20
    [part] = [p for m in engine.prompts[0] for p in m["content"] if p["type"] == "input_audio"]
    assert seconds(part) == pytest.approx(3, abs=0.12)


def seconds(part):
    with wave.open(io.BytesIO(base64.b64decode(part["input_audio"]["data"]))) as file:
        return file.getnframes() / file.getframerate()


async def test_a_pause_in_speech_starts_an_answer(store):
    engine = Talker(["I heard you."])
    async with serving(engine, store=store) as url, call(url, rate=RATE) as live:
        await live.hear(sound(1) + sound(1.5, loud=False))
        async with asyncio.timeout(10):
            async for event in live:
                if event["type"] == "response.output_text.done":
                    break


async def test_a_pause_is_noticed_soon(store):
    """Sound that waits somewhere on the way makes every answer later."""
    engine = Talker(*[["Yes."] for _ in range(3)])
    ended, waited = 0.0, []
    async with serving(engine, store=store) as url, call(url, rate=RATE, pause=0.5) as live:

        async def notice():
            async for event in live:
                if event["type"] == "input_audio_buffer.speech_stopped":
                    waited.append(time.perf_counter() - ended)

        noticing = asyncio.create_task(notice())
        due = time.perf_counter()
        for _ in range(3):
            for loud in (True, False):
                for _ in range(50):  # a second, as a microphone gives it
                    due += 0.02
                    await asyncio.sleep(max(0, due - time.perf_counter()))
                    await live.hear(sound(0.02, loud))
                ended = time.perf_counter() if loud else ended
        noticing.cancel()
        assert live.transport == "webrtc"
    assert len(waited) == 3 and min(waited) < 0.75, waited


@pytest.mark.parametrize("when", ["while the function runs", "while the model writes"])
async def test_it_goes_on_after_the_server_was_gone(store, when):
    pressed, running, go = [], asyncio.Event(), asyncio.Event()

    async def press(button: str):
        pressed.append(button)
        running.set()
        await go.wait()

    runs = when == "while the function runs"
    engine = Talker(press_next() if runs else [FOREVER], ["Done."])
    async with serving(engine, store=store) as url:
        port = int(place(url).rsplit(":")[-1])
        entered = call(url, tools=[press])
        live = await entered.__aenter__()
        live.watch(lambda: wall(100))
        asked = asyncio.create_task(live.ask("Do it"))
        while not engine.prompts or (runs and not running.is_set()):
            await asyncio.sleep(0.01)
    go.set()  # it finishes while there is no server
    async with serving(engine, store=store, port=port):
        assert await asyncio.wait_for(asked, 10) == "Done."
        assert live.transport == "webrtc"
        await entered.__aexit__(None, None, None)
    assert pressed == (["Next"] if runs else []) and len(engine.prompts) == 2


async def test_it_notices_a_connection_that_went_silent(store, monkeypatch):
    monkeypatch.setattr(rtc, "LISTEN", 0.05)
    engine = Talker(["Hi."])
    async with serving(engine, store=store) as url, call(url) as live:
        first = live._socket
        monkeypatch.setattr(other_end, "ALIVE_EVERY", 60)
        async with asyncio.timeout(5):
            while live._socket in (first, None):
                await asyncio.sleep(0.02)
        assert await live.ask("Hello") == "Hi."


@pytest.mark.parametrize("why", ["not installed", "no way through"])
async def test_it_uses_a_websocket_where_webrtc_cannot_connect(store, why, monkeypatch):
    if why == "not installed":
        monkeypatch.setattr("openpersist.server.app.rtc", None)
    else:
        monkeypatch.setattr(rtc, "TO_CONNECT", 0.5)
        monkeypatch.setattr(other_end, "_tuned", lambda answer: answer.replace("a=ice-pwd:", "a=ice-pwd:_"))
    engine = Talker(["Hello."])
    async with serving(engine, store=store) as url, call(url) as live:
        assert await live.ask("Hi") == "Hello."
        assert live.transport == "websocket"


async def test_it_connects_over_ipv6_on_windows(store, monkeypatch):
    if not has_ipv6():
        pytest.skip("this machine has no IPv6")
    send = selector_events._SelectorDatagramTransport.sendto

    def send_as_windows_does(self, data, addr=None):
        assert addr is None or len(addr) == 4, "WinError 10022"
        send(self, data, addr)

    monkeypatch.setattr(selector_events._SelectorDatagramTransport, "sendto", send_as_windows_does)
    monkeypatch.setattr(ice, "get_host_addresses", lambda **_: ["::1"])
    async with serving(Talker(["Hi."]), store=store) as url, call(url) as live:
        assert await live.ask("Hello") == "Hi."
        assert live.transport == "webrtc"


def has_ipv6() -> bool:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_DGRAM) as s:
            s.bind(("::1", 0))
    except OSError:
        return False
    return True


async def test_it_connects_though_the_first_answers_get_lost(store, monkeypatch):
    """Both ends begin the data channel, and in aiortc both then wait for each other for good."""
    send, lost = rtcsctptransport.RTCSctpTransport._send_chunk, []

    async def lose_two(self, chunk, verification_tag=None):
        if isinstance(chunk, rtcsctptransport.InitAckChunk) and len(lost) < 2:
            return lost.append(chunk)
        await send(self, chunk, verification_tag)

    monkeypatch.setattr(rtcsctptransport.RTCSctpTransport, "_send_chunk", lose_two)
    began = time.perf_counter()
    async with serving(Talker(["Hi."]), store=store) as url, call(url) as live:
        assert live.transport == "webrtc" and len(lost) == 2
        assert time.perf_counter() - began < 3


async def test_a_refusal_says_why(store):
    async with serving(Talker(), store=store) as url:
        with pytest.raises(openpersist.SessionError, match="unknown model"):
            async with openpersist.connect("other", server=place(url), transport="webrtc"):
                pass


async def test_an_address_without_a_server_is_named():
    with pytest.raises(openpersist.SessionError, match="there is no server at ws://127.0.0.1:9. Start one"):
        async with openpersist.connect(server="ws://127.0.0.1:9", transport="webrtc"):
            pass


async def test_without_the_packages_it_says_what_to_install(monkeypatch):
    monkeypatch.setattr(client, "rtc", None)
    with pytest.raises(openpersist.SessionError, match=r"openpersist\[webrtc\]"):
        async with openpersist.connect(transport="webrtc"):
            pass


async def test_large_pictures_are_made_to_fit(store):
    engine, file = Talker(["Noise."]), io.BytesIO()
    Image.frombytes("RGB", (1600, 1600), os.urandom(1600 * 1600 * 3)).save(file, "PNG")
    async with serving(engine, store=store) as url, call(url) as live:
        assert await live.ask("What is this?", file.getvalue(), wall(50)) == "Noise."
    assert len(pictures(engine.prompts[0])) == 2


def test_a_picture_leaves_faster_on_a_line_that_takes_it():
    encoder = rtc._Encoder()
    pacer = rtc._Pacer(None, encoder, 1)
    first = pacer.pace

    def report(line):
        pacer._used = pacer.pace
        pacer.learn(min(line, pacer.pace))

    for _ in range(10):
        report(50e6)
    assert 40e6 < pacer.pace <= 50e6
    report(5e6)  # it got slower
    assert pacer.pace == max(first, 4.5e6)
    pacer.learn(0)  # nothing was large enough to tell
    assert pacer.pace == max(first, 4.5e6)


def test_a_lost_picture_ends_a_fast_pace():
    encoder = rtc._Encoder()
    pacer = rtc._Pacer(None, encoder, 1)
    first, pacer._used = pacer.pace, pacer.pace
    pacer.learn(first)
    assert pacer.pace == 2 * first
    encoder.losses += 1
    pacer.learn(2 * first)
    assert pacer.pace == first
