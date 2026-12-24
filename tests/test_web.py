"""The JavaScript client in a real browser, with a scripted model and a pretend camera and microphone."""

import asyncio
import json
import sys
import threading
import wave
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from playwright.async_api import async_playwright
from service import serving
from test_conversation import FOREVER, RATE, WAIT, Talker, kinds, press, sound

sys.path.append(str(Path(__file__).parent.parent / "examples"))
import web

CONNECT = """async (options) => {
    const { connect } = await import("/openpersist.js");
    window.pressed = [];
    window.go = Promise.resolve();
    const run = async ({ button }) => { pressed.push(button); await go; return `${button} is pressed`; };
    const parameters = { type: "object", properties: { button: { type: "string" } }, required: ["button"] };
    window.live = await connect({ tools: [{ name: "press", parameters, run }], ...options });
    return live.id;
}"""


@asynccontextmanager
async def page_for(url, key="", recording=None):
    """The example's page. Its origin is known only once it is served, so it is given to the service here."""
    server = web.serve(url.split("/v1/")[0], key, "test", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    flags = ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"]
    if recording:
        flags.append(f"--use-file-for-fake-audio-capture={recording}")
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(args=flags)
            page = await browser.new_page()
            page.set_default_timeout(10_000)
            await page.goto(f"http://localhost:{server.server_port}")
            yield page
            await browser.close()
    finally:
        await asyncio.to_thread(server.shutdown)
        server.server_close()


class Anyone:
    """Lets the page in whatever its port is."""

    def __contains__(self, origin):
        return origin.startswith("http://localhost:")


def options(url, **more):
    return {"server": url.split("/v1/")[0], "model": "test", **more}


async def test_the_example_sees_hears_and_acts(store, entry, tmp_path):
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
        serving(engine, store=store, door=door, origins=() if key else Anyone(), app="") as url,
        page_for(url, key, recording) as page,
    ):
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
    async with serving(Talker(), store=store, app="") as url, page_for(url) as page:
        with pytest.raises(Exception, match="whether this page may connect"):
            await page.evaluate(CONNECT, options(url))


@pytest.mark.parametrize("when", ["while the function runs", "while the model writes"])
async def test_it_goes_on_after_the_server_was_gone(store, when):
    running = when == "while the function runs"
    engine = Talker([press("Export")] if running else [FOREVER], ["Done."])
    async with serving(engine, store=store, app="", origins=Anyone()) as url:
        port = int(url.split("/v1/")[0].rsplit(":")[-1])
        opened = page_for(url)
        page = await opened.__aenter__()
        await page.evaluate(CONNECT, options(url))
        await page.evaluate("window.go = new Promise((resolve) => (window.finish = resolve)); 0")
        await page.evaluate("window.asked = live.ask('Export it'); 0")
        if running:
            await page.wait_for_function("pressed.length")
        while not engine.prompts:
            await asyncio.sleep(0.01)
    await page.evaluate("finish()")  # it finishes while there is no server
    async with serving(engine, store=store, port=port, app="", origins=Anyone()):
        assert await page.evaluate("asked") == "Done."
        assert await page.evaluate("pressed") == (["Export"] if running else [])
        await opened.__aexit__(None, None, None)
    assert json.dumps(engine.prompts[-1]).count("Export it") == 1 and len(engine.prompts) == 2


async def test_a_new_page_does_not_repeat_a_call_it_knows_nothing_about(store):
    engine = Talker([press("Buy")], ["I will check first."])
    async with serving(engine, store=store, app="", origins=Anyone()) as url, page_for(url) as page:
        id = await page.evaluate(CONNECT, options(url))
        await page.evaluate("window.go = new Promise(() => {}); live.say('Buy it')")
        await page.wait_for_function("pressed.length")
        await page.reload()
        assert await page.evaluate(CONNECT, options(url, session=id)) == id
        while len(engine.prompts) < 2:
            await asyncio.sleep(0.01)
        assert await page.evaluate("pressed") == []
        assert engine.prompts[1][-1]["content"].startswith("unknown")


async def test_a_model_that_says_nothing_does_not_keep_the_page_waiting(store):
    engine = Talker([])
    async with serving(engine, store=store, app="", origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(CONNECT, options(url))
        assert await page.evaluate("live.ask('Hello')") == ""


async def test_losing_the_network_and_leaving(store):
    engine = Talker([WAIT], ["Back."])
    async with serving(engine, store=store, app="", origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(CONNECT, options(url))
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


async def test_a_page_needs_no_model_name_if_the_server_has_one(store):
    async with serving(Talker(), store=store, app="", origins=Anyone()) as url, page_for(url) as page:
        await page.evaluate(CONNECT, options(url, model=None))
        assert await page.evaluate("live.model") == "test"


async def test_frames_wait_for_each_other_on_a_slow_line(store):
    """The page draws a new picture every time, and the server confirms each one only when it is told to."""
    async with serving(Talker(), store=store, app="", origins=Anyone()) as url, page_for(url) as page:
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
