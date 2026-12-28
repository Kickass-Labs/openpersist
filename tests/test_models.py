import asyncio
import json
import urllib.request

import pytest
from service import ScriptedEngine, receive, serving
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from openpersist.server import models
from openpersist.server.engine import ModelServer


def named(name, **about):
    engine = ScriptedEngine()
    engine.model = name
    for key, value in about.items():
        setattr(engine, key, value)
    return engine


async def test_a_client_picks_a_model_and_a_session_stays_with_it(store):
    async with serving(named("small", max_sessions=1), named("large", hears=True), store=store) as url:
        small, large = (url.replace("model=test", f"model={name}") for name in ("small", "large"))
        async with connect(small) as socket:
            session = (await receive(socket))["session"]
            assert session["model"] == "small"
            with pytest.raises(InvalidStatus, match="503"):  # full, while the other model has room
                await connect(small)
            async with connect(large) as other:
                assert (await receive(other))["session"]["model"] == "large"
        with pytest.raises(InvalidStatus, match="409"):
            await connect(f"{large}&session={session['id']}")


async def test_the_models_are_listed(store):
    async with serving(named("small"), named("large", hears=True), store=store) as url:
        address = url.replace("ws://", "http://").split("/v1/")[0] + "/v1/models"
        answer = await asyncio.to_thread(urllib.request.urlopen, address)
        listed = json.loads(answer.read())["data"]
    assert answer.headers["Content-Type"] == "application/json"
    assert {m["id"]: m["input_modalities"] for m in listed} == {
        "small": ["text", "image"],
        "large": ["text", "image", "audio"],
    }


def test_models_from_a_file(tmp_path):
    file = tmp_path / "models.toml"
    file.write_text(
        '[a]\nurl = "http://a:8000"\nmax_sessions = 2\n'
        '["b-12b"]\nengine = "llama.cpp"\nurl = "https://b"\nkey = "B_KEY"\nhears = true\n'
    )
    for where in (str(file), file.read_text()):  # some hosts take variables, but no files
        check(*models.load({"MODELS": where, "B_KEY": "secret"}))


def check(a, b):
    assert not a.sleeps
    assert (a.model, a.max_sessions, a.hears, a.separates_customers) == ("a", 2, False, True)
    assert (b.model, b.max_sessions, b.hears, b.separates_customers) == ("b-12b", None, True, False)
    assert b._http.headers["Authorization"] == "Bearer secret"


async def test_clients_are_told_who_else_gets_their_data(store):
    whisper = named("whisper", company="B", picked=False)
    engines = named("ours"), named("theirs", company="A", ears=whisper, keeps_to_patterns=False)
    async with serving(*engines, store=store) as url:
        address = url.replace("ws://", "http://").split("/v1/")[0] + "/v1/models"
        answer = await asyncio.to_thread(urllib.request.urlopen, address)
        ours, theirs = json.loads(answer.read())["data"]
        with pytest.raises(InvalidStatus, match="404"):  # the browser agent needs answers held to a pattern
            await connect(url.replace("model=test", "model=theirs"))
    assert (ours["sent_to"], theirs["sent_to"]) == ([], ["A", "B"])
    assert (ours["input_modalities"], theirs["input_modalities"]) == (
        ["text", "image"],
        ["text", "image", "audio"],
    )


@pytest.mark.parametrize(
    "text",
    [
        *("", "a = 1", "[a]", '[a]\nurl = "http://a"\nkey = "NOT_SET"', '[a]\nurl = "http://a"\nhear = true'),
        '[a]\nurl = "http://a"\noptions = {a = 1}',
        '[a]\nurl = "http://a"\nears = "b"\n[b]\nurl = "http://b"',  # which takes no audio
    ],
)
def test_a_wrong_file_is_refused(tmp_path, text):
    file = tmp_path / "models.toml"
    file.write_text(text)
    with pytest.raises(ValueError):
        models.load({"MODELS": str(file)})


def test_one_model_from_the_environment():
    [engine] = models.load({"ENGINE_URL": "http://a:8000", "MODEL": "a", "HEARS": "1"})
    assert (engine.model, engine.hears) == ("a", True)


def test_what_is_missing_is_named():
    with pytest.raises(ValueError, match="set ENGINE_URL and MODEL"):
        models.load({})
    with pytest.raises(ValueError, match="set MODEL,"):
        models.load({"ENGINE_URL": "http://a:8000"})


def test_only_a_server_that_keeps_prompts_can_read_ahead():
    env = {"MODELS": '["m"]\nengine = "vllm"\nurl = "https://a"\nahead = true\n'}
    assert models.load(env)[0].ahead
    with pytest.raises(ValueError, match="ahead"):
        models.load(env, {"vllm": ModelServer})


async def test_whoever_connects_wakes_the_model_and_the_one_that_writes_down_speech(store):
    woken = []

    class Sleeper(ScriptedEngine):
        def wake(self):
            woken.append(self.model)

    engine = Sleeper()
    engine.ears = Sleeper()
    engine.ears.model = "ears"
    async with serving(engine, store=store) as url, connect(url) as socket:
        await receive(socket)
        assert woken == ["test", "ears"]
