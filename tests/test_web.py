"""The JavaScript client in a real browser, with a scripted model and a pretend camera and microphone."""

import asyncio
import base64
import json
import os
import sys
import threading
import wave
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from playwright.async_api import async_playwright
from service import serving
from test_conversation import FOREVER, RATE, WAIT, Talker, kinds, press, sound
from test_rtc import shade
from test_voice import LETTER, with_voice

from openpersist.server.engine import Piece, Unavailable

sys.path.append(str(Path(__file__).parent.parent / "examples"))
import web

CONNECT = """async (options) => {
    const { connect } = await import("/openpersist.js");
    window.pressed = [];
    window.go = Promise.resolve();
    const run = async ({ button }) => { pressed.push(button); await go; return `${button} is pressed`; };
    const parameters = { type: "object", properties: { button: { type: "string" } }, required: ["button"] };
    window.live = await connect({ tools: [window.next ?? { name: "press", parameters, run }], ...options });
    return live.id;
}"""


def _chromium(recording):
    flags = ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"]
    return {"args": flags + ([f"--use-file-for-fake-audio-capture={recording}"] if recording else [])}


# BROWSER=firefox or webkit, which is Safari's engine, runs these tests there. Only Chromium can take a recording for
# the microphone, so in the others the page plays it.
BROWSER = os.environ.get("BROWSER", "chromium")
FLAGS = {
    "chromium": _chromium,
    "firefox": lambda _: {
        "firefox_user_prefs": {"media.autoplay.default": 0, "media.autoplay.blocking_policy": 0}
    },
    "webkit": lambda _: {},
}
PLAYED = """(recording) => {
    MediaDevices.prototype.getUserMedia = async (wanted) => {
        const context = new AudioContext();
        const buffer = await context.decodeAudioData(Uint8Array.from(atob(recording), (c) => c.charCodeAt()).buffer);
        const source = Object.assign(context.createBufferSource(), { buffer });
        const ear = context.createMediaStreamDestination();
        source.connect(ear);
        await context.resume();
        source.start();
        const camera = document.createElement("canvas");
        camera.getContext("2d").fillRect(0, 0, 100, 100);
        const [video] = camera.captureStream(10).getVideoTracks();
        setInterval(() => camera.getContext("2d").fillRect(0, 0, 100, 100), 100);
        return new MediaStream([...(wanted.video ? [video] : []), ...ear.stream.getAudioTracks()]);
    };
}"""


@asynccontextmanager
async def page_for(url, key="", recording=None):
    """The example's page. Its origin is known only once it is served, so it is given to the service here."""
    server = web.serve(url.split("/v1/")[0], key, "test", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        async with async_playwright() as p:
            browser = await getattr(p, BROWSER).launch(**FLAGS[BROWSER](recording))
            page = await browser.new_page()
            if recording and BROWSER != "chromium":
                played = base64.b64encode(Path(recording).read_bytes()).decode()
                await page.add_init_script(f"({PLAYED})({json.dumps(played)})")
            page.set_default_timeout(10_000)
            # In a container, Firefox finds no way out to others from a page at `localhost`.
            host = "127.0.0.1" if BROWSER == "firefox" else "localhost"
            await page.goto(f"http://{host}:{server.server_port}")
            yield page
            await browser.close()
    finally:
        await asyncio.to_thread(server.shutdown)
        server.server_close()


class Anyone:
    """Lets the page in whatever its port is."""

    def __contains__(self, origin):
        return origin.startswith(("http://localhost:", "http://127.0.0.1:"))


@pytest.fixture(params=["websocket", "webrtc"])
def transport(request):
    return request.param


def options(url, **more):
    return {"server": url.split("/v1/")[0], "model": "test", **more}


async def test_the_example_sees_hears_and_acts(store, entry, tmp_path, transport):
    if BROWSER == "webkit" and transport == "webrtc" and sys.platform == "linux":
        pytest.skip(
            "on Linux, WebKit turns silence into loud noise on the way to WebRTC, also without our code"
        )
    recording = str(tmp_path / "speech.wav")
    with wave.open(recording, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(sound(1) + sound(30, loud=False))
    lamp = [{"name": "set_lamp", "arguments": '{"colour": "red"}'}]
    engine = Talker([lamp], ["It is ", "red now."], ["Hello."])
    door, key = entry
    async with (
        serving(engine, store=store, door=door, origins=() if key else Anyone()) as url,
        page_for(url, key, recording) as page,
    ):
        await page.goto(f"{page.url}?transport={transport}")
        await page.click("#start")
        await page.get_by_text("Model: It is red now.").wait_for()
        await page.get_by_text("You: Words 1").wait_for()
        assert await page.evaluate("document.getElementById('lamp').style.background") == "red"
        await page.fill("#text", "Hi")
        await page.click("#send")
        await page.get_by_text("Model: Hello.").wait_for()
    assert set(kinds(engine.prompts[0][-1])) == {"image_url", "input_audio", "text"}
    # A picture that didn't change isn't shown again, so there may be nothing after the result.
    [result] = [message for message in engine.prompts[1] if message["role"] == "tool"]
    assert result["content"] == "The lamp is red."


async def test_a_page_that_is_not_allowed_is_refused(store):
    async with serving(Talker(), store=store) as url, page_for(url) as page:
        with pytest.raises(Exception, match="whether this page may connect"):
            await page.evaluate(CONNECT, options(url))


@pytest.mark.parametrize("when", ["while the function runs", "while the model writes"])
async def test_it_goes_on_after_the_server_was_gone(store, when, transport):
    running = when == "while the function runs"
    engine = Talker([press("Export")] if running else [FOREVER], ["Done."])
    async with serving(engine, store=store, origins=Anyone()) as url:
        port = int(url.split("/v1/")[0].rsplit(":")[-1])
        opened = page_for(url)
        page = await opened.__aenter__()
        await page.evaluate(CONNECT, options(url, transport=transport))
        await page.evaluate("window.go = new Promise((resolve) => (window.finish = resolve)); 0")
        await page.evaluate("window.asked = live.ask('Export it'); 0")
        if running:
            await page.wait_for_function("pressed.length")
        while not engine.prompts:
            await asyncio.sleep(0.01)
    await page.evaluate("finish()")  # it finishes while there is no server
    async with serving(engine, store=store, port=port, origins=Anyone()):
        assert await page.evaluate("asked") == "Done."
        assert await page.evaluate("pressed") == (["Export"] if running else [])
        await opened.__aexit__(None, None, None)
    assert json.dumps(engine.prompts[-1]).count("Export it") == 1 and len(engine.prompts) == 2


async def test_a_new_page_does_not_repeat_a_call_it_knows_nothing_about(store, transport):
    engine = Talker([press("Buy")], ["I will check first."])
    async with serving(engine, store=store, origins=Anyone()) as url, page_for(url) as page:
        id = await page.evaluate(CONNECT, options(url, transport=transport))
        await page.evaluate("window.go = new Promise(() => {}); live.say('Buy it')")
        await page.wait_for_function("pressed.length")
        await page.reload()
        assert await page.evaluate(CONNECT, options(url, session=id, transport=transport)) == id
        while len(engine.prompts) < 2:
            await asyncio.sleep(0.01)
        assert await page.evaluate("pressed") == []
        assert engine.prompts[1][-1]["content"].startswith("unknown")


async def test_a_model_that_says_nothing_does_not_keep_the_page_waiting(store):
    engine = Talker([])
    async with serving(engine, store=store, origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(CONNECT, options(url))
        assert await page.evaluate("live.ask('Hello')") == ""


async def test_a_result_that_is_too_long_is_cut_off_and_the_model_is_told(store):
    engine = Talker([press("Export")], ["That is a lot."])
    async with serving(engine, store=store, origins=Anyone()) as url, page_for(url) as page:
        run = "run: () => 'x' + '\\u{1F600}'.repeat(15000)"  # so that the cut goes through one of them
        await page.evaluate(f"window.next = {{ name: 'press', {run} }}; 0")
        await page.evaluate(CONNECT, options(url))
        assert await page.evaluate("live.ask('Export it')") == "That is a lot."
    told = engine.prompts[1][-1]["content"]
    assert told.endswith("[cut off here: this is the beginning of 30001 characters]")
    assert 9_000 < told.count("\U0001f600") < 10_000
    told.encode()  # no half of one is left


async def test_a_question_that_is_refused_says_why(store):
    async with serving(Talker(), store=store, origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(CONNECT, options(url))
        why = await page.evaluate("live.ask('a'.repeat(20001)).catch((e) => e.message)")
        assert "1 to 20000 characters" in why


async def test_losing_the_network_and_leaving(store, transport):
    engine = Talker([WAIT], ["Back."])
    async with serving(engine, store=store, origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(CONNECT, options(url, transport=transport))
        await page.evaluate("live.on('closed', ({ error }) => (window.why = error.message)); 0")
        await page.evaluate("live.see('data:image/jpeg;base64,b25l')")  # so that there is something to watch
        await page.evaluate("dispatchEvent(new Event('offline'))")
        await page.evaluate("window.asked = live.ask('Hello'); 0")
        await page.wait_for_timeout(500)
        await page.evaluate("live.answer()")
        assert await page.evaluate("asked") == "Back."
        await page.evaluate("live.close()")
        assert "closed by this page" in await page.evaluate("why")
        assert "closed by this page" in await page.evaluate("live.say('x').catch((e) => e.message)")
        assert await page.evaluate("live.transport") == transport


async def test_it_connects_at_once_when_the_browser_is_online_again(store):
    async with serving(Talker(["Back."]), store=store, origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(CONNECT, options(url))
        waited = await page.evaluate(
            """async () => {
              Math.random = () => 1; // so that it waits 0.25, 0.5, 1 and then 2 seconds
              const Real = WebSocket;
              const fourth = new Promise((resolve) => {
                let tries = 0;
                window.WebSocket = function () {
                  if (++tries === 4) resolve();
                  throw new Error("no network");
                };
              });
              dispatchEvent(new Event("offline"));
              await fourth;
              window.WebSocket = Real;
              const back = new Promise((resolve) => live.on("connected", resolve));
              await new Promise((resolve) => setTimeout(resolve, 100)); // until it waits
              const began = performance.now();
              dispatchEvent(new Event("online"));
              await back;
              return performance.now() - began;
            }"""
        )
        assert waited < 1000


async def test_a_page_needs_no_model_name_if_the_server_has_one(store):
    async with serving(Talker(), store=store, origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(CONNECT, options(url, model=None))
        assert await page.evaluate("live.model") == "test"


async def test_a_function_that_changes_nothing_on_the_screen_costs_no_time(store, monkeypatch, transport):
    monkeypatch.setattr("openpersist.server.conversation.WAIT_FOR_PICTURE", 60)
    engine = Talker([press("Export")], ["It is exported."])
    async with serving(engine, store=store, origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(CONNECT, options(url, transport=transport))
        await page.evaluate("live.see('data:image/jpeg;base64,b25l')")
        async with asyncio.timeout(10):
            assert await page.evaluate("live.ask('Export it')") == "It is exported."


async def test_the_first_answer_has_seen_a_picture_even_from_a_slow_camera(store, transport):
    engine = Talker(["A door."])
    async with serving(engine, store=store, origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(CONNECT, options(url, transport=transport))
        async with asyncio.timeout(10):
            said = await page.evaluate(
                """() => {
                  const door = document.createElement("canvas");
                  door.getContext("2d").fillRect(0, 0, 50, 50);
                  live.watch(() => new Promise((done) => setTimeout(done, 300, door)));
                  return live.ask("What do you see?");
                }"""
            )
        assert said == "A door."
    assert "image_url" in json.dumps(engine.prompts[0])


async def test_what_a_picture_takes_counts_towards_the_pause_after_it(store):
    async with serving(Talker(), store=store, origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(CONNECT, options(url))
        between = await page.evaluate(
            """async () => {
              const taken = [];
              live.watch(async () => {
                taken.push(performance.now());
                await new Promise((done) => setTimeout(done, 100));
                return `data:image/jpeg;base64,${btoa(String(taken.length))}`;
              }, { every: 0.15 });
              await new Promise((done) => setTimeout(done, 1500));
              return taken.slice(1).map((at, i) => at - taken[i]).sort((a, b) => a - b);
            }"""
        )
        assert between[len(between) // 2] < 200


async def test_frames_wait_for_each_other_on_a_slow_line(store):
    """The page draws a new picture every time, and the server confirms each one only when it is told to."""
    async with serving(Talker(), store=store, origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(
            """() => {
              const { send } = WebSocket.prototype;
              window.sent = 0;
              WebSocket.prototype.send = function (data) {
                const { event_id, ...event } = JSON.parse(data);
                if (event.type !== "input_image_buffer.append") return send.call(this, data);
                sent++;
                window.confirm = () => send.call(this, data);
              };
            }"""
        )
        await page.evaluate(CONNECT, options(url))
        await page.evaluate(
            "live.watch(() => `data:image/jpeg;base64,${btoa(String(Math.random()))}`, { every: 0.02 }); 0"
        )
        await page.wait_for_function("sent === 1")
        await page.wait_for_timeout(300)
        assert await page.evaluate("sent") == 1
        await page.evaluate("confirm()")
        await page.wait_for_function("sent === 2")


async def test_it_acts_while_someone_is_still_speaking(store, tmp_path, transport):
    recording = str(tmp_path / "speech.wav")
    with wave.open(recording, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(sound(30))
    engine = Talker([press("Export")], *([WAIT] for _ in range(200)))
    async with (
        serving(engine, store=store, origins=Anyone()) as url,
        page_for(url, recording=recording) as page,
    ):
        await page.evaluate(CONNECT, options(url, early=0.3, transport=transport))
        await page.evaluate("window.heard = []; live.on('*', ({ type }) => heard.push(type)); 0")
        await page.evaluate("live.listen().then(() => 0)")
        await page.wait_for_function("pressed.length === 1")
        assert "input_audio_buffer.speech_stopped" not in await page.evaluate("heard")


async def test_without_a_pause_only_the_page_decides_when_something_was_said(store, tmp_path, transport):
    recording = str(tmp_path / "speech.wav")
    with wave.open(recording, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(sound(30))
    engine = Talker(["I heard you."])
    async with (
        serving(engine, store=store, origins=Anyone()) as url,
        page_for(url, recording=recording) as page,
    ):
        await page.evaluate(CONNECT, options(url, pause=None, transport=transport))
        await page.evaluate("live.listen().then(() => 0)")
        await page.wait_for_timeout(1000)
        assert not engine.prompts
        await page.evaluate("live.answer()")
        while not engine.prompts:
            await asyncio.sleep(0.01)
    assert "input_audio" in kinds(engine.prompts[0][-1])


async def test_what_a_function_changed_is_in_the_video_before_the_model_goes_on(store):
    """The video and the results travel separately, so the server has to wait for the right frame."""
    engine = Talker(*[[press("Next")] for _ in range(5)], ["Done."])
    async with serving(engine, store=store, origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(
            """() => {
              const wall = Object.assign(document.createElement("canvas"), { width: 1280, height: 720 });
              window.paintWall = (shade) => {
                const context = wall.getContext("2d");
                context.fillStyle = `rgb(${shade}, ${shade}, ${shade})`;
                context.fillRect(0, 0, 1280, 720);
                context.fillStyle = "white"; // as there is on most screens
                context.fillRect(0, 0, 200, 200);
              };
              window.wall = wall;
              paintWall(20);
              const run = ({ button }) => { pressed.push(button); paintWall(20 + 40 * pressed.length); };
              window.next = { name: "press", parameters: { type: "object" }, run };
            }"""
        )
        await page.evaluate(CONNECT, options(url, transport="webrtc"))
        await page.evaluate("live.watch(wall); 0")
        assert await page.evaluate("live.ask('Press it five times')") == "Done."
        assert await page.evaluate("live.transport") == "webrtc"
    shades = [
        shade([p for m in prompt for p in m["content"] if p["type"] == "image_url"][-1])
        for prompt in map(shown, engine.prompts)
    ]
    assert all(abs(seen - (20 + 40 * i)) < 5 for i, seen in enumerate(shades)), shades


def shown(prompt):
    return [message for message in prompt if isinstance(message["content"], list)]


@pytest.mark.parametrize("why", ["not installed", "no way through", "not in this browser"])
async def test_it_uses_a_websocket_where_webrtc_cannot_connect(store, why, monkeypatch):
    engine = Talker(["Hello."])
    if why == "not installed":
        monkeypatch.setattr("openpersist.server.app.rtc", None)
    async with serving(engine, store=store, origins=Anyone()) as url, page_for(url) as page:
        if why == "no way through":  # the page never learns where the server is
            await page.evaluate(
                """() => {
                  const { setRemoteDescription } = RTCPeerConnection.prototype;
                  RTCPeerConnection.prototype.setRemoteDescription = function ({ type, sdp }) {
                    return setRemoteDescription.call(this, { type, sdp: sdp.replace(/a=candidate.*\\r\\n/g, "").replace(/a=ice-pwd:./g, "a=ice-pwd:_") });
                  };
                }"""
            )
        elif why == "not in this browser":
            await page.evaluate("delete window.RTCPeerConnection; delete window.MediaStream")
        await page.evaluate(CONNECT, options(url, transport="webrtc"))
        assert await page.evaluate("live.transport") == "websocket"
        await page.evaluate("live.watch(document.createElement('canvas')); 0")
        assert await page.evaluate("live.ask('Hi')") == "Hello."


async def test_a_page_is_told_why_webrtc_was_refused(store):
    async with serving(Talker(), store=store, origins=Anyone()) as url, page_for(url) as page:
        with pytest.raises(Exception, match="unknown model"):
            await page.evaluate(CONNECT, options(url, model="other", transport="webrtc"))


async def test_a_large_picture_is_made_to_fit(store):
    engine = Talker(["Noise."])
    async with serving(engine, store=store, origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(CONNECT, options(url, transport="webrtc"))
        await page.evaluate(
            """() => {
              window.noise = Object.assign(document.createElement("canvas"), { width: 1280, height: 1280 });
              const context = noise.getContext("2d");
              const image = context.createImageData(1280, 1280);
              for (let i = 0; i < image.data.length; i++) image.data[i] = i % 4 === 3 ? 255 : Math.random() * 256;
              context.putImageData(image, 0, 0);
            }"""
        )
        assert await page.evaluate("live.ask('What is this?', { pictures: [noise] })") == "Noise."
    assert "image_url" in kinds(engine.prompts[0][-1])


async def test_a_page_hears_that_the_model_is_still_starting(store, monkeypatch):
    monkeypatch.setattr("openpersist.server.conversation.TELL_AFTER", 0)
    away = [Unavailable("the model is starting")]
    engine = Talker(away, away, ["Hi."])
    async with serving(engine, store=store, origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(CONNECT, options(url))
        await page.evaluate("live.on('error', ({ error }) => (window.why = error.message)); 0")
        assert await page.evaluate("live.ask('Hello')") == "Hi."
        assert "the model is starting" in await page.evaluate("why")


async def test_a_page_carries_out_a_call_while_the_next_is_written(store):
    """And once it stops the answer, what has not begun is called off."""
    written, going = [Piece(i, "press", json.dumps({"button": name})) for i, name in enumerate("AB")], []

    class Slow(Talker):
        async def stream(self, *args, **more):
            async for part in super().stream(*args, **more):
                if part is written[1] and not going:
                    while "A" not in await page.evaluate("pressed"):
                        await asyncio.sleep(0.01)
                    going.append(True)
                yield part

    engine = Slow([*written, press("A") + press("B")], ["Done."], [*written, FOREVER], ["Fine."])
    async with serving(engine, store=store, origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(CONNECT, options(url))
        assert await page.evaluate("live.ask('Press them')") == "Done."
        assert await page.evaluate("pressed") == ["A", "B"]

        await page.evaluate("() => { pressed = []; go = new Promise((done) => (window.end = done)); }")
        await page.evaluate("() => { window.asked = live.ask('Press them'); }")
        await page.wait_for_function("pressed.length === 1")
        await asyncio.sleep(0.1)
        await page.evaluate("live.stop()")
        assert await page.evaluate("asked") == ""
        await page.evaluate("end()")
        await asyncio.sleep(0.1)
        assert len(engine.prompts) == 3
        assert await page.evaluate("live.ask('And now?')") == "Fine."
        assert await page.evaluate("pressed") == ["A"]
    results = [m["content"] for m in engine.prompts[-1] if m["role"] == "tool"]
    assert results[-2:] == ["A is pressed", "not carried out: the app stopped this answer"]


HUM = """(loud) => live.hear(Int16Array.from({ length: 24000 * 0.6 }, (_, i) => loud * 6000 * Math.sin(i / 20)))"""


@pytest.mark.parametrize("duplex", [False, True])
async def test_talking_over_the_voice_stops_it(store, duplex):
    engine = Talker(["One two three. Four five six seven eight nine ten."], ["Go on."])
    with_voice(engine)
    async with serving(engine, store=store, origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(CONNECT, options(url, voice="F1", duplex=duplex))
        await page.evaluate("live.on('*', (event) => (window.seen ??= []).push(event.type)); live.speak()")
        assert (
            await page.evaluate("live.ask('Count')") == "One two three. Four five six seven eight nine ten."
        )
        await page.wait_for_timeout(1200)  # of 2.5 seconds
        await page.evaluate(HUM, 1)
        await page.wait_for_timeout(100)
        await page.evaluate(HUM, 0)
        await page.wait_for_function("seen.filter((type) => type === 'response.done').length === 2")
        await page.evaluate("live.close()")
    heard = engine.prompts[1][1]["content"]
    assert heard.startswith("One two three.") and "ten" not in heard


async def test_the_voice_is_played_over_webrtc_too(store):
    engine = Talker(["One two."])
    with_voice(engine)
    async with serving(engine, store=store, origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(
            """() => {
              const { start } = AudioBufferSourceNode.prototype;
              window.played = 0;
              AudioBufferSourceNode.prototype.start = function (at) {
                played += this.buffer.duration;
                start.call(this, at);
              };
            }"""
        )
        await page.evaluate(CONNECT, options(url, voice="F1", transport="webrtc"))
        await page.evaluate("live.speak().then(() => 0)")
        assert await page.evaluate("live.ask('Count')") == "One two."
        assert await page.evaluate("live.transport") == "webrtc"
        assert await page.evaluate("played") == pytest.approx(8 * LETTER / 1000, abs=0.01)
