"""Functions that the model doesn't wait for. In both clients."""

import asyncio
import json
import subprocess
from pathlib import Path

import pytest
from service import receive, serving
from test_conversation import Talker, sound
from test_web import CONNECT, Anyone, options, page_for
from websockets.asyncio.client import connect

import openpersist
from openpersist.client import session


def place(url):
    return url.split("/v1/")[0]


def calls(*names):
    return [[{"name": name, "arguments": "{}"} for name in names]]


def said(prompt):
    return json.dumps(prompt)


async def until(done):
    async with asyncio.timeout(5):
        while not done():
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("how", ["typed", "spoken"])
async def test_it_sees_hears_and_acts_while_a_slow_function_runs(store, how):
    finish, halted, looks = asyncio.Event(), asyncio.Event(), []

    @openpersist.background
    async def render():
        """Takes minutes"""
        await finish.wait()
        return "stopped halfway"

    async def halt():
        """Stops the rendering"""
        halted.set()
        return "ok"

    async def picture():
        looks.append(1)
        return b"screen %d" % len(looks)

    engine = Talker(calls("render"), ["It runs."], calls("halt"), ["Stopping."], ["It stopped halfway."])
    async with (
        serving(engine, store=store) as url,
        openpersist.connect("test", server=place(url), pause=0.2, tools=[render, halt]) as live,
    ):
        live.watch(picture, every=0.02)
        assert await live.ask("Render it") == "It runs."
        before = len(looks)
        await asyncio.sleep(0.2)
        assert len(looks) > before + 3
        if how == "typed":
            await live.say("Stop it")
        else:
            await live.hear(sound(0.5) + sound(0.5, loud=False))
        await asyncio.wait_for(halted.wait(), 5)
        await until(lambda: len(engine.prompts) == 4)
        finish.set()
        async with asyncio.timeout(5):
            async for event in live:
                if event["type"] == "response.output_text.done" and "halfway" in event["text"]:
                    break
    assert "started, and it runs in the background" in said(engine.prompts[1])
    last = engine.prompts[4][-1]
    assert "render has ended" in said(last) and "stopped halfway" in said(last)
    assert "image_url" in said(last)  # a fresh look, as after every function


async def test_the_same_job_is_not_started_twice_and_a_failure_is_told(store):
    started, finish = [], asyncio.Event()

    @openpersist.background
    async def fetch():
        """Downloads it"""
        started.append(1)
        await finish.wait()
        raise OSError("the disk is full")

    engine = Talker(
        calls("fetch"),
        ["On it."],
        calls("fetch"),
        ["Still."],
        ["The disk is full."],
        calls("fetch"),
        ["Again."],
    )
    async with (
        serving(engine, store=store) as url,
        openpersist.connect("test", server=place(url), tools=[fetch]) as live,
    ):
        await live.ask("Fetch it")
        assert await live.ask("And?") == "Still."
        assert len(started) == 1 and "already running" in said(engine.prompts[3])
        finish.set()
        await until(lambda: len(engine.prompts) == 5)
        assert "failed: OSError: the disk is full" in said(engine.prompts[4][-1])
        assert await live.ask("Try again") == "Again."
    assert len(started) == 2


@pytest.mark.parametrize("noticed", [False, True])
@pytest.mark.parametrize("what", ["a function ends", "something is typed"])
async def test_what_comes_while_the_server_is_gone_is_told_once_it_is_back(store, monkeypatch, what, noticed):
    finish, asked, send = asyncio.Event(), [], session._send_on

    async def count(socket, type, **fields):
        asked.extend([type] if type == "response.create" else [])
        await send(socket, type, **fields)

    monkeypatch.setattr(session, "_send_on", count)

    @openpersist.background
    async def render():
        """Takes minutes"""
        await finish.wait()
        return "the film is ready"

    engine = Talker(calls("render"), ["It runs."], ["It is ready."])
    async with serving(engine, store=store) as url:
        port = int(place(url).rsplit(":")[-1])
        entered = openpersist.connect("test", server=place(url), tools=[render])
        live = await entered.__aenter__()
        await live.ask("Render it")
    if noticed:
        async with asyncio.timeout(5):
            async for event in live:
                if event["type"] == "disconnected":
                    break
    before = len(asked)
    if what == "a function ends":
        finish.set()
    else:
        saying = asyncio.create_task(live.say("the film is ready"))
    await asyncio.sleep(0.05)
    async with serving(engine, store=store, port=port):
        await until(lambda: len(engine.prompts) == 3)
        await asyncio.sleep(0.3)
        if what == "something is typed":
            await saying
        await entered.__aexit__(None, None, None)
    assert len(asked) == before + 1 and len(engine.prompts) == 3  # not twice
    assert said(engine.prompts[2]).count("the film is ready") == 1


async def test_what_ends_while_another_function_runs_does_not_cut_that_one_off(store):
    finish, go = asyncio.Event(), asyncio.Event()

    @openpersist.background
    async def render():
        """Takes minutes"""
        await finish.wait()
        return "the film is ready"

    async def move():
        """Takes a second"""
        finish.set()
        await go.wait()
        return "moved"

    engine = Talker(calls("render", "move"), ["Both are done."])
    async with (
        serving(engine, store=store) as url,
        openpersist.connect("test", server=place(url), tools=[render, move]) as live,
    ):
        asked = asyncio.create_task(live.ask("Render and move"))
        await finish.wait()
        await asyncio.sleep(0.2)
        assert len(engine.prompts) == 1  # it waits for `move`
        go.set()
        assert await asyncio.wait_for(asked, 5) == "Both are done."
    assert "the film is ready" in said(engine.prompts[1]) and "moved" in said(engine.prompts[1])


async def test_a_long_result_fits_into_a_message(store):
    @openpersist.background
    async def read():
        """Reads a book"""
        return "a" * 50_000

    engine = Talker(calls("read"), ["Reading."], ["Long."], ["Long."])
    async with (
        serving(engine, store=store) as url,
        openpersist.connect("test", server=place(url), tools=[read]) as live,
    ):
        await live.say("Read it")
        await until(lambda: "cut off here" in said(engine.prompts[-1:]))


def test_it_is_not_for_functions_that_only_report():
    def door():
        """Someone is at the door"""

    for mark in (
        lambda: openpersist.once(openpersist.background(door)),
        lambda: openpersist.background(openpersist.once(door)),
    ):
        with pytest.raises(TypeError, match="not both"):
            mark()


async def test_a_page_goes_on_while_a_slow_function_runs(store):
    engine = Talker(calls("render"), ["It runs."], calls("halt"), ["Stopping."], ["It stopped halfway."])
    async with serving(engine, store=store, origins=Anyone()) as url, page_for(url) as page:
        connecting = CONNECT.replace("[window.next ??", "window.jobs ?? [window.next ??")
        await page.evaluate("""() => {
            const slow = new Promise((resolve) => (window.finish = resolve));
            window.jobs = [
                { name: "render", description: "Slow", background: true, run: () => slow },
                { name: "halt", description: "Stops it", run: () => (window.halted = true) },
            ];
        }""")
        await page.evaluate(connecting, options(url))
        assert await page.evaluate("live.ask('Render it')") == "It runs."
        assert await page.evaluate("live.ask('Stop it')") == "Stopping."
        assert await page.evaluate("halted")
        await page.evaluate("finish('stopped halfway'); 0")
        await until(lambda: len(engine.prompts) == 5)
    assert "render has ended" in said(engine.prompts[4][-1]) and "stopped halfway" in said(
        engine.prompts[4][-1]
    )


NODE = """
import { connect } from %s;
const tools = [{ name: "press", description: "Press it", run: () => "pressed" }];
const live = await connect({ server: process.argv[1], tools, rate: 16000, pause: 0.2, screens: 1, notes: false, oneAtATime: true });
let shown = 0;
live.watch(() => Uint8Array.from([0xff, 0xd8, ++shown]), { every: 0.02 });
const heard = new Promise((resolve) => live.on("conversation.item.input_audio_transcription.completed", resolve));
console.log(await live.ask("Press it", { pictures: [Buffer.from([0x89, 0x50, 0x4e, 0x47, 1, 2])] }));
const loud = Int16Array.from({ length: 16000 }, (_, i) => 6000 * Math.sin(i / 20));
await live.hear(loud);
await live.hear(new Int16Array(16000));
console.log((await heard).transcript);
await live.listen().catch((error) => console.log(error.message));
console.log(live.id);
live.close();
"""


async def test_the_javascript_client_runs_without_a_browser(store):
    client = json.dumps((Path(__file__).parent.parent / "web" / "openpersist.js").as_uri())
    engine = Talker(calls("press"), ["It is pressed."], ["Hello."], *[["Hm."]] * 5)
    async with serving(engine, store=store) as url:
        done = await asyncio.to_thread(
            subprocess.run,
            ["node", "--input-type=module", "-e", NODE % client, place(url)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        *printed, id = done.stdout.splitlines()
        async with connect(f"{url}{'&' if '?' in url else '?'}session={id}") as socket:
            assert (await receive(socket))["session"]["notes"] is False
    assert printed == [
        "It is pressed.",
        "Words 1",
        "there is no microphone here; send the sound with `hear`",
    ], done.stderr
    assert "data:image/png;base64,iVBOR" not in done.stdout
    assert "data:image/png" in said(engine.prompts[0]) and "data:image/jpeg" in said(engine.prompts[0])
