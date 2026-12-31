"""Finding models in Ollama, LM Studio, vLLM and llama.cpp, and trying one. The answers were recorded from the real
programs on 2026-12-24 (Ollama 0.40.25, LM Studio's llmster, vLLM 0.35.0, llama.cpp b13636), and shortened."""

import argparse
import json

import httpx
import pytest

import openpersist
from openpersist.server import local, platforms
from openpersist.server.engine import VLLM as VLLMServer
from openpersist.server.engine import EngineError, InklingOnVLLM, LMStudio, OpenAIFormat, TooMuch, Usage
from openpersist.server.local import Computer
from openpersist.server.platforms import Found, Problem

OLLAMA = {
    "/api/version": {"version": "0.40.25"},
    "/api/tags": {
        "models": [
            {
                "name": "smolvlm:latest",
                "size": 545590388,
                "details": {"context_length": 8192},
                "capabilities": ["completion", "vision"],
            },
            {
                "name": "gemma4:e2b",
                "size": 4092392538,
                "details": {"context_length": 131072},
                "capabilities": ["completion", "vision", "audio", "tools", "thinking"],
            },
            {
                "name": "big:cloud",
                "size": 300,
                "remote_host": "https://ollama.com:443",
                "capabilities": ["completion", "vision", "tools"],
            },
            {"name": "nomic-embed-text:latest", "size": 1, "capabilities": ["embedding"]},
        ]
    },
}
LM_STUDIO = {
    "/lmstudio-greeting": {"lmstudio": True},
    "/api/v1/models": {
        "models": [
            {
                "type": "llm",
                "key": "gemma",
                "size_bytes": 4092392352,
                "loaded_instances": [],
                "max_context_length": 131072,
                "capabilities": {"vision": True, "trained_for_tool_use": True},
            },
            {"type": "embedding", "key": "nomic", "loaded_instances": [], "max_context_length": 2048},
        ]
    },
}
VLLM = {
    "/version": {"version": "0.35.0"},
    "/v1/models": {"data": [{"id": "tiny", "owned_by": "vllm", "max_model_len": 4096}]},
}
LLAMA_CPP = {
    "/props": {
        "build_info": "b13636-20ec61bb6",
        "modalities": {"vision": False, "video": False, "audio": False},
        "chat_template_caps": {"supports_tools": True},
        "default_generation_settings": {"n_ctx": 4096},
    },
    "/v1/models": {"data": [{"id": "/models/gemma-4-E2B-it-Q4_K_M.gguf", "owned_by": "llamacpp"}]},
    "/api/tags": {"models": []},
}
OPEN_ROUTER = {
    "/v1/models": {
        "data": [
            {
                "id": "a/sees",
                "architecture": {"input_modalities": ["text", "image"]},
                "supported_parameters": ["tools"],
            },
            {
                "id": "b/reads",
                "architecture": {"input_modalities": ["text"]},
                "supported_parameters": ["temperature"],
            },
        ]
    }
}
OPENPERSIST = {"/v1/models": {"data": [{"id": "gemma-4-12b", "sent_to": []}]}}


@pytest.fixture
def servers(monkeypatch):
    """What runs where, by address: what each path answers, as data or a function of the request's body.

    Returns that, to be filled, and every request that was made.
    """
    running, asked = {}, []

    def answer(request):
        server = running.get(f"{request.url.scheme}://{request.url.netloc.decode()}")
        if server is None:
            raise httpx.ConnectError("All connection attempts failed", request=request)
        asked.append(request)
        said = server.get(request.url.path)
        if callable(said):
            said = said(json.loads(request.content))
        if isinstance(said, httpx.Response):
            return said
        if said is None and "/lmstudio-greeting" in server:  # it really answers 200 to everything
            return httpx.Response(200, json={"error": "Unexpected endpoint or method."})
        return httpx.Response(404) if said is None else httpx.Response(200, json=said)

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **options: client(transport=httpx.MockTransport(answer), **options)
    )
    monkeypatch.setattr(platforms.shutil, "which", lambda program: None)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    return running, asked


@pytest.mark.parametrize(
    ("server", "platform", "found"),
    [
        (
            OLLAMA,
            "Ollama",
            [
                ("smolvlm:latest", False, "can't call functions"),
                ("gemma4:e2b", True, ""),
                ("big:cloud", False, "runs at ollama.com, and not on this computer"),
            ],
        ),
        (LM_STUDIO, "LM Studio", [("gemma", False, "")]),
        (VLLM, "vLLM", [("tiny", None, "")]),
        (LLAMA_CPP, "llama.cpp", [("gemma-4-E2B-it-Q4_K_M", False, "can't take pictures")]),
        (
            OPEN_ROUTER,
            "Another server",
            [("a/sees", False, ""), ("b/reads", False, "can't take pictures or call functions")],
        ),
        (OPENPERSIST, "", []),
        ({}, "", []),
    ],
)
async def test_each_platform_is_known_and_what_its_models_can_do(servers, server, platform, found):
    servers[0]["http://127.0.0.1:5000"] = server
    models = await platforms.at("http://127.0.0.1:5000/v1/")
    assert [(m.name, m.hears, m.lacks) for m in models] == found
    assert {m.platform for m in models} == ({platform} if found else set())


async def test_an_older_ollama_is_asked_about_each_model(servers):
    old = {"/api/version": {"version": "0.9"}, "/api/tags": {"models": [{"name": "a", "size": 1}]}}
    servers[0]["http://127.0.0.1:11434"] = old | {"/api/show": lambda _: {"capabilities": ["completion"]}}
    [model] = await platforms.at("http://127.0.0.1:11434")
    assert model.lacks == "can't take pictures or call functions"


async def test_everything_on_this_computer_is_found(servers, monkeypatch):
    running, _ = servers
    running |= {"http://127.0.0.1:7000": OLLAMA, "http://127.0.0.1:8000": VLLM}
    running["http://127.0.0.1:8080"] = OPENPERSIST
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:7000")
    monkeypatch.setattr(
        platforms.shutil, "which", lambda program: "/bin/x" if "lms" in program else None
    )  # on Windows, Python 3.11 takes only text here, no Path
    found, notes = await platforms.here()
    assert {m.name for m in found} == {"smolvlm:latest", "gemma4:e2b", "big:cloud", "tiny"}
    [note] = notes
    assert "LM Studio is installed" in note
    assert "lms server start" in note


async def test_a_platform_without_a_model_says_how_to_get_one(servers, monkeypatch):
    servers[0]["http://127.0.0.1:11434"] = OLLAMA | {"/api/tags": {"models": []}}
    monkeypatch.setattr(platforms.shutil, "which", lambda program: "/bin/x" if program == "ollama" else None)
    found, [note] = await platforms.here()
    assert not found
    assert "ollama pull" in note
    with pytest.raises(Problem, match="ollama pull"):
        await local.borrow("", "http://127.0.0.1:11434", Computer("Linux", False))


async def test_a_server_that_makes_no_sense_does_not_hide_the_others(servers):
    running, _ = servers
    running |= {"http://127.0.0.1:11434": OLLAMA, "http://127.0.0.1:8000": {"/v1/models": {"data": [1]}}}
    running["http://127.0.0.1:1234"] = {"/props": httpx.Response(401)}
    found, notes = await platforms.here()
    assert len(found) == 3
    assert any("not understood" in note for note in notes)
    assert any("ENGINE_KEY" in note for note in notes)


@pytest.mark.parametrize(
    ("address", "asks"),
    [
        ("https://openrouter.ai/api/v1", "/api/v1/chat/completions"),
        ("https://openrouter.ai/api/v1/chat/completions", "/api/v1/chat/completions"),
        ("https://api.deepinfra.com/v1/openai", "/v1/openai/chat/completions"),
    ],
)
async def test_services_have_their_places(servers, address, asks):
    running, asked = servers
    models = OPEN_ROUTER["/v1/models"]
    running["https://openrouter.ai"] = {"/api/v1/models": models}
    running["https://api.deepinfra.com"] = {"/v1/openai/models": models}
    found = await platforms.at(address, "key")
    assert [model.lacks for model in found] == ["", "can't take pictures or call functions"]
    engine = platforms.connect(found[0], "key")
    with pytest.raises(EngineError):
        await engine.complete([], 1)
    assert asked[-1].url.path == asks
    assert asked[-1].headers["Authorization"] == "Bearer key"


# Trying a model

RIGHT = {"left": "yellow", "right": "red"}


def ollama_says(*lines):
    return lambda _: httpx.Response(200, text="".join(json.dumps(line) + "\n" for line in lines))


def ollama_calls(**arguments):
    call = {"id": "c", "function": {"index": 0, "name": "report_colors", "arguments": arguments}}
    end = {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop"}
    counts = {"prompt_eval_count": 196, "prompt_eval_cached_count": 191, "eval_count": 15}
    message = {"role": "assistant", "content": "", "tool_calls": [call]}
    return ollama_says({"message": message, "done": False}, end | counts)


def ollama(servers, says):
    servers[0]["http://127.0.0.1:11434"] = OLLAMA | {"/api/chat": says}
    gemma = Found("gemma4:e2b", True, True, True, platform="Ollama", url="http://127.0.0.1:11434")
    return platforms.connect(gemma)


async def test_ollama_gets_what_a_session_sends_in_its_own_format(servers):
    engine = ollama(servers, ollama_calls(**RIGHT))
    await platforms.try_out(engine)
    body = json.loads(servers[1][-1].content)
    _, first, called, result, then = body["messages"]
    assert first["content"] == "Report the colors."
    assert then["images"] != first["images"]
    assert not first["images"][0].startswith("data:")
    assert called["tool_calls"][0]["function"]["arguments"] == {"left": "blue", "right": "green"}
    assert (result["tool_name"], result["tool_call_id"]) == ("report_colors", called["tool_calls"][0]["id"])
    assert body["options"]["num_ctx"] == 14_336
    assert (body["think"], body["truncate"], body["stream"]) == (False, False, True)
    parts = [part async for part in engine.stream([], [])]
    assert parts[-1] == Usage(196, 191, 15)
    assert json.loads(parts[-2][0]["arguments"]) == RIGHT


async def test_ollama_writes_speech_down(servers):
    whole = {"message": {"role": "assistant", "content": "Press it."}, "done": True, "done_reason": "stop"}
    engine = ollama(servers, lambda _: whole)
    sound = {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}
    assert await engine.write_down([sound]) == "Press it."
    [message] = json.loads(servers[1][-1].content)["messages"]
    assert message["images"] == ["UklGRg=="]
    assert message["content"].endswith("\n[img]")  # after the words that ask for it


async def test_ollama_says_when_a_prompt_is_too_long(servers):
    said = "request (20079 tokens) exceeds the available context size (14336 tokens), try increasing it"
    engine = ollama(servers, lambda _: httpx.Response(400, json={"error": said}))
    with pytest.raises(TooMuch):
        [part async for part in engine.stream([], [])]


@pytest.mark.parametrize(
    ("says", "why"),
    [
        (ollama_calls(left="blue", right="green"), "should have called"),  # what the first picture showed
        (ollama_says({"message": {"content": "Yellow!"}, "done": True, "done_reason": "stop"}), "in words"),
        (
            ollama_says({"message": {"content": "Hm"}, "done": True, "done_reason": "length"}),
            "come to an end",
        ),
        (ollama_says({"error": "out of memory"}), "gave an error"),
    ],
)
async def test_a_model_that_can_not_do_it_is_told_apart(servers, says, why):
    with pytest.raises(Problem, match=why):
        await platforms.try_out(ollama(servers, says))


def events(*deltas):
    lines = [{"choices": [{"delta": delta, "finish_reason": None}]} for delta in deltas]
    text = "".join(f"data: {json.dumps(line)}\n\n" for line in lines) + "data: [DONE]\n\n"
    return httpx.Response(200, text=text)


@pytest.mark.parametrize("hears", [True, False])
async def test_vllm_is_asked_whether_the_model_hears(servers, hears):
    call = {"index": 0, "id": "a", "function": {"name": "report_colors", "arguments": json.dumps(RIGHT)}}

    def chat(body):
        if body.get("stream"):
            return events({"tool_calls": [call]})
        if hears:
            return {"choices": [{"message": {"content": None}}]}
        return httpx.Response(400, json={"error": {"message": "At most 0 audio(s) may be provided"}})

    servers[0]["http://127.0.0.1:8000"] = VLLM | {"/v1/chat/completions": chat}
    engine = await local.borrow("tiny", "", Computer("Linux", False))
    assert engine.hears == hears


async def test_vllm_without_its_tool_flags_says_which(servers):
    said = '"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set'
    refused = httpx.Response(400, json={"error": {"message": said, "code": 400}})
    servers[0]["http://127.0.0.1:8000"] = VLLM | {"/v1/chat/completions": lambda _: refused}
    with pytest.raises(Problem, match="vLLM was started without"):
        await local.borrow("tiny", "", Computer("Linux", False))


async def test_vllm_is_told_which_flags_a_known_model_needs(servers):
    [tiny] = VLLM["/v1/models"]["data"]
    muse = {"/v1/models": {"data": [tiny | {"root": "meta-models/Muse-Glimmer-1.5-30B-NVFP4"}]}}
    refused = httpx.Response(400, text='"auto" tool choice requires --enable-auto-tool-choice')
    servers[0]["http://127.0.0.1:8000"] = VLLM | muse | {"/v1/chat/completions": lambda _: refused}
    with pytest.raises(Problem, match="--tool-call-parser=muse_glimmer --reasoning-parser=muse_glimmer"):
        await local.borrow("tiny", "", Computer("Linux", False))


async def test_a_model_that_always_thinks_is_tried_until_it_has_room_for_it(servers, capsys):
    call = {"index": 0, "id": "a", "function": {"name": "report_colors", "arguments": json.dumps(RIGHT)}}

    def chat(body):
        if not body.get("stream"):
            return httpx.Response(400, json={"error": {"message": "At most 0 audio(s) may be provided"}})
        if body["max_tokens"] < 1_000:  # it is cut off while it thinks
            cut = {"choices": [{"delta": {"reasoning": "Hm"}, "finish_reason": "length"}]}
            return httpx.Response(200, text=f"data: {json.dumps(cut)}\n\ndata: [DONE]\n\n")
        return events({"reasoning": "Hm."}, {"tool_calls": [call]})

    servers[0]["http://127.0.0.1:8000"] = VLLM | {"/v1/chat/completions": chat}
    engine = await local.borrow("tiny", "", Computer("Linux", False))
    assert engine.always_thinks
    assert "always thinks first" in capsys.readouterr().out


async def test_a_server_that_shows_thoughts_is_not_used(servers):
    def chat(body):
        if not body.get("stream"):
            return httpx.Response(400, json={"error": {"message": "At most 0 audio(s) may be provided"}})
        return events({"content": "The left is yellow.</think>"}, {"content": "Done."})

    servers[0]["http://127.0.0.1:8000"] = VLLM | {"/v1/chat/completions": chat}
    with pytest.raises(Problem, match="--reasoning-parser"):
        await local.borrow("tiny", "", Computer("Linux", False))


@pytest.mark.parametrize(("loaded", "room"), [([], 14_336), ([{"config": {"context_length": 4096}}], 4096)])
async def test_lm_studio_makes_enough_room_but_leaves_a_loaded_model_alone(servers, loaded, room):
    [gemma, _] = LM_STUDIO["/api/v1/models"]["models"]
    about = {"/api/v1/models": {"models": [gemma | {"loaded_instances": loaded}]}}
    load = {"/api/v1/models/load": lambda body: {"status": "loaded"}}
    servers[0]["http://127.0.0.1:1234"] = LM_STUDIO | about | load
    engine = LMStudio("http://127.0.0.1:1234", "gemma")
    await engine.prepare()
    assert engine.context == room
    loads = [json.loads(r.content) for r in servers[1] if r.url.path.endswith("/load")]
    assert loads == ([] if loaded else [{"model": "gemma", "context_length": 14_336}])


# Choosing one


@pytest.mark.parametrize(
    ("memory", "chosen"), [(16, ["hears", "large", "small"]), (8, ["small"]), (0, ["small"])]
)
def test_the_best_that_fits_comes_first(memory, chosen):
    found = [
        Found("small", True, True, False, size=4),
        Found("large", True, True, False, size=14),
        Found("hears", True, True, True, size=8),
        Found("blind", False, True, True, size=4),
        Found("unknown", size=4),
    ]
    assert [m.name for m in local.best(found, Computer("Linux", False, "a card", memory))] == chosen


async def test_a_session_runs_on_a_model_that_ollama_has(servers, tmp_path):
    ollama(servers, ollama_calls(**RIGHT))
    engine = await local.borrow("", "", Computer("Windows", False, "RTX 4080", 16))
    servers[0]["http://127.0.0.1:11434"]["/api/chat"] = ollama_says(
        {"message": {"content": "Hel"}, "done": False},
        {"message": {"content": "lo."}, "done": True, "done_reason": "stop"},
    )
    port = local._free_port()
    async with (
        local.serving(engine, port, tmp_path, []),
        openpersist.connect("gemma4:e2b", server=f"ws://127.0.0.1:{port}") as live,
    ):
        assert await live.ask("Hi") == "Hello."


async def test_a_model_that_fails_is_left_out_unless_it_was_asked_for(servers, capsys):
    ollama(servers, ollama_calls(left="red", right="red"))
    assert await local.borrow("", "", Computer("Linux", False)) is None
    assert "gemma4:e2b can't be used" in capsys.readouterr().out
    with pytest.raises(Problem, match="should have called"):
        await local.borrow("gemma4:e2b", "", Computer("Linux", False))


async def test_what_can_be_used_is_said_with_every_wrong_name(servers):
    servers[0]["http://127.0.0.1:11434"] = OLLAMA
    with pytest.raises(Problem, match="no model llava.*gemma4:e2b, gemma-4-12b"):
        await local.borrow("llava", "", Computer("Linux", False))
    with pytest.raises(Problem, match="smolvlm:latest can't call functions"):
        await local.borrow("smolvlm", "", Computer("Linux", False))


async def test_a_server_elsewhere_gets_its_key_and_is_named_to_apps(servers, monkeypatch):
    call = {"index": 0, "id": "a", "function": {"name": "report_colors", "arguments": json.dumps(RIGHT)}}
    chat = {"/v1/chat/completions": lambda _: events({"tool_calls": [call]})}
    servers[0].update({"https://gpu.example.com": OPEN_ROUTER | chat, "http://127.0.0.1:11434": OLLAMA})
    monkeypatch.setenv("ENGINE_KEY", "secret")
    engine = await local.borrow("", "https://gpu.example.com", Computer("Linux", False))
    assert (type(engine), engine.model, engine.company) == (OpenAIFormat, "a/sees", "gpu.example.com")
    assert {r.headers["Authorization"] for r in servers[1]} == {"Bearer secret"}
    servers[1].clear()
    await platforms.here()  # what runs here has nothing to do with that key
    assert not any("Authorization" in r.headers for r in servers[1])
    with pytest.raises(Problem, match="https://gpu.example.com"):
        await local.borrow("", "gpu.example.com", Computer("Linux", False))
    with pytest.raises(Problem, match="open connection"):
        await local.borrow("", "http://gpu.example.com", Computer("Linux", False))


async def test_the_list_says_what_works_what_does_not_and_what_to_type(
    servers, monkeypatch, capsys, tmp_path
):
    servers[0]["http://127.0.0.1:11434"] = OLLAMA
    monkeypatch.setattr(local, "this_computer", lambda: Computer("Linux", False, "RTX 4060", 8))
    await local.list_models(tmp_path)
    use, no = capsys.readouterr().out.split("You can't use:")
    assert "gemma4:e2b" in use
    assert "gemma-4-e4b" in use
    assert "gemma-4-12b" not in use  # too large
    assert "suits this computer best" not in use  # the one in Ollama will do
    assert "can't call functions" in no
    assert "openpersist up --model" in no


async def test_a_server_that_is_still_starting_is_waited_for(servers, monkeypatch, capsys):
    call = {"index": 0, "id": "a", "function": {"name": "report_colors", "arguments": json.dumps(RIGHT)}}
    away, answers = httpx.Response(503), [httpx.Response(503), events({"tool_calls": [call]})]
    server = {"/props": away, "/v1/chat/completions": lambda _: answers.pop(0)}
    servers[0]["https://gpu.example.com"] = server

    async def sleep(seconds):
        server.pop("/props", None)
        server["/v1/models"] = OPEN_ROUTER["/v1/models"]

    monkeypatch.setattr(local.asyncio, "sleep", sleep)
    engine = await local.borrow("", "https://gpu.example.com", Computer("Linux", False))
    assert engine.model == "a/sees"
    assert "still starting" in capsys.readouterr().out
    assert not answers  # the model was waited for too, after the server
    monkeypatch.setattr(local, "WAKES_IN", -1)
    server["/props"] = away
    with pytest.raises(Problem, match="could be reached"):
        await local.borrow("", "https://gpu.example.com", Computer("Linux", False))


async def test_a_wrong_key_is_told_apart_from_a_missing_one(servers, monkeypatch):
    servers[0]["https://gpu.example.com"] = {"/props": httpx.Response(401)}
    with pytest.raises(Problem, match="wants a key"):
        await local.borrow("", "https://gpu.example.com", Computer("Linux", False))
    monkeypatch.setenv("ENGINE_KEY", "wrong")
    with pytest.raises(Problem, match="did not take the key"):
        await local.borrow("", "https://gpu.example.com", Computer("Linux", False))


async def test_inkling_is_asked_in_its_own_way_whatever_it_is_called(servers):
    url = "http://127.0.0.1:8000"
    for name, root, kind in (
        ("tiny", "thinkingmachines/Inkling-2-Mini", InklingOnVLLM),
        ("inkling-2-mini", "/models/abc", InklingOnVLLM),
        ("tiny", "Qwen/Qwen4-35B-A3B-FP8", VLLMServer),
    ):
        models = {"data": [{"id": name, "root": root, "owned_by": "vllm"}]}
        servers[0][url] = VLLM | {"/v1/models": models}
        [found] = await platforms.at(url)
        assert type(platforms.connect(found)) is kind


async def test_windows_finds_lm_studio_while_its_server_is_off(servers, monkeypatch):
    monkeypatch.setattr(
        platforms.shutil, "which", lambda program: program.endswith("lms.exe") and program or None
    )
    _, notes = await platforms.here()
    assert any("LM Studio is installed" in note for note in notes)


async def test_vllm_is_known_whichever_of_its_two_servers_runs(servers):
    url = "http://127.0.0.1:8000"
    for name in ("vllm", "vllm-frontend-rs"):
        models = {"data": [{"id": "glm-5.3-flash", "root": "zai-org/GLM-5.3-Flash", "owned_by": name}]}
        servers[0][url] = VLLM | {"/v1/models": models}
        [found] = await platforms.at(url)
        assert type(platforms.connect(found)) is VLLMServer
        assert "--reasoning-parser=glm47" in found.start_with


async def test_our_own_model_is_not_downloaded_if_a_server_here_has_it(
    servers, monkeypatch, capsys, tmp_path
):
    monkeypatch.setattr(local, "this_computer", lambda: Computer("Linux", False, "RTX 4080", 16))
    models = {"data": [{"id": "gemma-4-12b", "owned_by": "vllm", "max_model_len": 12_288}]}
    server = servers[0]["http://127.0.0.1:8000"] = VLLM | {"/v1/models": models}
    await local.list_models(tmp_path)
    assert capsys.readouterr().out.count("gemma-4-12b") == 1
    call = {"index": 0, "id": "a", "function": {"name": "report_colors", "arguments": json.dumps(RIGHT)}}
    server["/v1/chat/completions"] = lambda body: (
        events({"tool_calls": [call]}) if body.get("stream") else httpx.Response(400)
    )
    served = []

    async def serve(service, port, name, *_):
        served.append(name)

    async def no_download(*_):
        raise AssertionError("downloads our own")

    monkeypatch.setattr(local, "_serve", serve)
    monkeypatch.setattr(local, "llama_server", no_download)
    monkeypatch.setattr(local, "_go_before_others", lambda: None)
    options = {"at": "", "folder": tmp_path, "port": 8099, "origin": [], "ears": "none", "llama_server": None}
    options |= {"ahead": True, "reflexes": True, "voice": "none"}
    await local.up(argparse.Namespace(model="gemma-4-12b", **options))
    assert served == ["gemma-4-12b"]
    assert "Found gemma-4-12b in vLLM" in capsys.readouterr().out
    # The same name on a server that can't be used, or on none, leads to our own.
    models["data"][0]["id"] = "tiny"
    assert await local.borrow("gemma-4-12b", "", Computer("Linux", False)) is None
