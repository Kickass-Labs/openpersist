import asyncio
import json
import re
from contextlib import nullcontext, suppress

import httpx
import pytest

from openpersist.server import engine as engines
from openpersist.server.engine import (
    THINK,
    VLLM,
    AskAgain,
    EngineError,
    InklingOnVLLM,
    InTurns,
    LlamaCpp,
    Media,
    Ollama,
    OpenAIFormat,
    Piece,
    Starting,
    TooLong,
    TooMuch,
    Unavailable,
    Usage,
    as_json,
)

TOOL = {"name": "press", "description": "", "parameters": {"type": "object", "properties": {}}}


async def test_what_a_remote_model_server_is_sent():
    asked = []

    def answer(request):
        asked.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    engine = VLLM("https://example.com", "m", key="id.secret", session_header="X-Session")
    engine._http._transport = httpx.MockTransport(answer)
    engine._http._mounts = {}
    assert await engine.complete([], 5, customer="acme", session="s1") == "hi"
    [request] = asked
    assert request.headers["Authorization"] == "Bearer id.secret"
    assert request.headers["X-Session"] == "s1"
    assert b'"cache_salt":"acme"' in request.content


def test_inkling_is_held_to_one_answer_without_thinking():
    """Checked by hand with xgrammar 0.2.9, which vLLM 0.35.0 uses: it takes an answer, and no thinking."""
    options = InklingOnVLLM("https://example.com", "m")._options("acme")
    assert options["cache_salt"] == "acme"
    assert options["chat_template_kwargs"] == {"reasoning_effort": "none"}
    held = json.loads(options["structured_outputs"]["structural_tag"])["format"]["elements"]
    assert [m["token"] for m in (held[0], held[1], held[3])] == [200001, 200004, 200010]
    assert held[2]["type"] == "any_text"


def test_inkling_thinks_before_it_may_call_functions():
    """Checked by hand with xgrammar 0.2.9: it takes a thought, and then words, calls, or both."""
    engine = InklingOnVLLM("https://example.com", "m")
    for must_call in (False, True):
        body = engine._with_tools({"messages": [{"role": "user"}]}, [TOOL], must_call)
        assert body["tools"][0]["function"]["name"] == "press"
        assert "tool_choice" not in body
        reply = json.loads(body["structured_outputs"]["structural_tag"])["format"]
        thought, reply = reply["elements"]
        assert thought["elements"][1]["token"] == 200008
        if not must_call:
            words, reply = reply["elements"]
            assert words["elements"][1]["token"] == 200004
        [before, calls] = reply["elements"]
        assert (before["type"], calls["type"]) == ("optional", "plus")
        [_, name, marker, begin, arguments, _, _] = calls["content"]["elements"][0]["elements"]
        assert (name["value"], marker["token"]) == ("press", 200049)
        assert begin["value"] == '{"name":"press","args":'
        assert arguments["json_schema"] == TOOL["parameters"]


def test_a_model_may_think_for_as_long_as_it_was_given():
    for engine in (VLLM("https://example.com", "m"), LlamaCpp("https://example.com", "m")):
        assert engine._options("")["chat_template_kwargs"] == {"enable_thinking": False}
        engine.thoughts = 60
        assert engine._options("")["chat_template_kwargs"] == {"enable_thinking": True}
    assert VLLM("https://example.com", "m")._options("").get("thinking_token_budget") is None


def test_nothing_is_added_to_what_a_model_is_told():
    said = [{"role": "user", "content": "a"}, {"role": "tool", "content": "done"}]
    for name in ("inkling-2-mini", "gemma-4-12b"):
        assert LlamaCpp("http://127.0.0.1:1", name)._request(said, "", "")["messages"] == said


@pytest.mark.parametrize(
    ("kind", "refuses", "sent"),
    [
        (VLLM, "", {"chat_template_kwargs": THINK | {"reasoning_effort": "high"}}),
        (LlamaCpp, "", {"chat_template_kwargs": THINK | {"reasoning_effort": "high"}}),
        (OpenAIFormat, "", {"reasoning_effort": "high"}),
        (OpenAIFormat, "reasoning_effort", {"reasoning": {"effort": "high"}}),
        (Ollama, "", {"think": "high"}),
        (Ollama, '"think": "high"', {"think": True}),
        (
            Ollama,
            '"think": "high" "think": true',
            {"think": False},
        ),  # it can't think, and answers all the same
    ],
)
async def test_what_an_app_asks_for_is_sent_on(kind, refuses, sent):
    asked = []

    def answer(request):
        body = json.loads(request.content)
        if "messages" not in body:  # llama.cpp's own requests
            return httpx.Response(404)
        asked.append(body)
        said = json.dumps(body)
        if any(
            part and part in said
            for part in re.findall(r'"think": (?:"high"|true)|reasoning_effort', refuses)
        ):
            return httpx.Response(400, text="reasoning_effort or think value is not supported")
        if kind is Ollama:
            end = {"message": {"content": "ok"}, "done": True, "done_reason": "stop"}
            return httpx.Response(200, text=json.dumps(end))
        return httpx.Response(200, text=lines(delta(reasoning_content="Hm."), delta("stop", content="ok")))

    engine = kind("http://127.0.0.1:1", "m")
    engine._http._transport, engine._http._mounts = httpx.MockTransport(answer), {}
    usual = engine.manner
    while True:
        try:
            parts = [
                p
                async for p in engine.stream(
                    [{"role": "user", "content": "a"}], [TOOL], temperature=0.7, effort="high"
                )
            ]
            break
        except AskAgain:
            continue
    assert (
        parts[0] == "ok" and engine.manner == usual
    )  # the thought was wanted, so nothing is learned from it
    body = asked[-1]
    assert {name: body[name] for name in sent} == sent
    assert body.get("temperature", body.get("options", {}).get("temperature")) == 0.7


def test_inkling_does_not_think_again_about_a_result():
    engine = InklingOnVLLM("https://example.com", "m")
    body = engine._with_tools({"messages": [{"role": "user"}, {"role": "tool"}]}, [TOOL], False)
    assert json.loads(body["structured_outputs"]["structural_tag"])["format"]["type"] == "or"


def test_a_key_is_never_sent_unencrypted():
    with pytest.raises(ValueError, match="https"):
        VLLM("http://example.com", "m", key="secret")


@pytest.mark.parametrize(
    "written, passed_on",
    [
        ("<|channel>thought\n<channel|>Done.", "Done."),
        ("<|channel>thought\nThe button is blue.<channel|>\nDone.", "Done."),
        ("Yes. <|channel>thought\n<channel|>Done.", "Yes. Done."),
        ("<think>\n\n</think>\n\nDone.", "Done."),
        ("[THINK]The button is blue.[/THINK]Done.", "Done."),
        ("<|channel>thought\n<channel|>", ""),
        ("<|channel>thought\nIt never ends", ""),
        ("a < b, a <| b and <|chan", "a < b, a <| b and <|chan"),
    ],
)
async def test_thoughts_are_not_passed_on_however_they_are_cut_up(written, passed_on):
    for size in (1, 3, 100):
        parts = [written[i : i + size] for i in range(0, len(written), size)]
        events = [{"choices": [{"delta": {"content": part}}]} for part in parts]
        lines = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
        engine = VLLM("http://127.0.0.1:1", "test")
        engine._http._transport = httpx.MockTransport(lambda _, lines=lines: httpx.Response(200, text=lines))
        assert "".join([part async for part in engine.stream([], [])]) == passed_on
        await engine.close()


def answered_by(engine, answer):
    engine._http._transport, engine._http._mounts = httpx.MockTransport(answer), {}
    return engine


def lines(*events, end="data: [DONE]\n\n"):
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events) + end


def delta(finish=None, **delta):
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


def test_only_functions_that_take_something_are_held_to_their_schema():
    takes = TOOL | {"parameters": {"type": "object", "properties": {"key": {"type": "string"}}}}
    nothing, something = VLLM("https://a", "m")._tools([TOOL, takes])
    assert "strict" not in nothing["function"]
    assert something["function"]["strict"] is True


@pytest.mark.parametrize(
    ("last", "counts"), [('{"b": 1}', True), ("{}", True), ('{"b": "so f', False), ("", False)]
)
async def test_a_whole_call_counts_even_if_the_model_went_on_until_it_was_cut_off(last, counts):
    """Qwen3.5-9B on vLLM 0.34 wrote tabs, and the session then never looked at the screen again."""
    written = ['{"b": 0}', last]
    calls = [
        {"index": i, "id": str(i), "function": {"name": "press", "arguments": arguments}}
        for i, arguments in enumerate(written)
    ]
    text = lines(delta(tool_calls=calls), delta("length"))
    engine = answered_by(VLLM("https://a", "m"), lambda _: httpx.Response(200, text=text))
    got = []
    with nullcontext() if counts else pytest.raises(TooLong):
        async for part in engine.stream([], [TOOL]):
            got.append(part)
    whole = [{"name": "press", "arguments": arguments} for arguments in written]
    assert [part for part in got if isinstance(part, list)] == ([whole] if counts else [])


STEP = {"type": "object", "properties": {"text": {"type": "string"}, "at": {"type": "array", "maxItems": 2}}}


def steps(most):
    properties = {"steps": {"type": "array", "maxItems": most, "items": STEP}, "all": {"type": "array"}}
    return TOOL | {"parameters": {"type": "object", "properties": properties}}


@pytest.mark.parametrize("size", [1, 7, 1000])
@pytest.mark.parametrize(
    ("most", "written", "kept"),
    [
        (1, '{"steps":[{"text":"left"},{"text":"left"},{"te', '{"steps":[{"text":"left"}]}'),
        (2, '{"steps":[{"text":"a"},{"text":"b"},{"te', '{"steps":[{"text":"a"},{"text":"b"}]}'),
        (2, '{"steps":[{"text":"a"},{"text":"b"}]}', '{"steps":[{"text":"a"},{"text":"b"}]}'),
        (1, r'{"steps":[{"text":"],\\\"[,"},{"te', r'{"steps":[{"text":"],\\\"[,"}]}'),
        (
            1,
            '{"steps":[{"at":[1,2],"text":"a"}],"all":[1,2,3]}',
            '{"steps":[{"at":[1,2],"text":"a"}],"all":[1,2,3]}',
        ),
        (3, '{"steps":[{"at":[1,2,3', '{"steps":[{"at":[1,2]}]}'),
    ],
)
async def test_a_call_ends_where_its_list_is_full(most, written, kept, size):
    """Gemma 4 12B wrote one step again and again for a tool that takes one, and llama.cpp let it."""
    parts = [written[i : i + size] for i in range(0, len(written), size)]
    first = delta(tool_calls=[{"index": 0, "id": "a", "function": {"name": "press", "arguments": ""}}])
    rest = [delta(tool_calls=[{"index": 0, "function": {"arguments": part}}]) for part in parts]
    text = lines(first, *rest, delta("length"))
    engine = answered_by(VLLM("https://a", "m"), lambda _: httpx.Response(200, text=text))
    got = [part async for part in engine.stream([], [steps(most)])]
    assert "".join(part.arguments for part in got if isinstance(part, Piece)) == kept
    assert got[-1] == [{"name": "press", "arguments": kept}]


@pytest.mark.parametrize("more", [{"tool_calls": [{"index": 0, "function": {"arguments": "x"}}]}, {}])
async def test_a_model_that_keeps_watching_need_not_stop_writing_by_itself(monkeypatch, more):
    """Qwen4 35B wrote arguments that nobody asked for, or something that vLLM didn't pass on, for up to 21 s."""
    monkeypatch.setattr(engines, "WAIT_ENDS", 0.1)
    call = {"index": 0, "id": "a", "function": {"name": engines.WAIT, "arguments": '{"x": "'}}

    async def endless():
        yield lines(delta(tool_calls=[call])).removesuffix("data: [DONE]\n\n").encode()
        while True:
            yield lines(delta(**more)).removesuffix("data: [DONE]\n\n").encode()
            await engines.asyncio.sleep(0.01)

    engine = answered_by(VLLM("https://a", "m"), lambda _: httpx.Response(200, content=endless()))
    async with engines.asyncio.timeout(5):
        got = [part async for part in engine.stream([], [TOOL])]
    assert got[-1] == [{"name": engines.WAIT, "arguments": "{}"}]


@pytest.mark.parametrize("numbered", [True, False])
async def test_calls_are_put_together_however_a_server_sends_them(numbered):
    parts = [
        {"index": 0, "id": "a", "type": "function", "function": {"name": "press", "arguments": ""}},
        {"index": 0, "function": {"arguments": '{"b":'}},
        {"index": 0, "function": {"arguments": " 1}"}},
        {"index": 1, "id": "b", "function": {"name": "press", "arguments": "{}"}},
    ]
    if not numbered:
        parts = [{k: v for k, v in part.items() if k != "index"} for part in parts]
    events = [
        *(
            delta(role="assistant", content=None, reasoning_content="Hm"),
            *(delta(tool_calls=[p]) for p in parts),
        ),
        delta("tool_calls"),
        {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 3, "prompt_tokens_details": None}},
    ]
    text = ": PROCESSING\n\n" + lines(*events).replace("data: ", "data:")
    engine = answered_by(VLLM("https://a", "m"), lambda _: httpx.Response(200, text=text))
    *pieces, calls, used = [part async for part in engine.stream([], [TOOL])]
    assert pieces == [Piece(0, "press", '{"b":'), Piece(0, "press", " 1}"), Piece(1, "press", "{}")]
    assert calls == [{"name": "press", "arguments": '{"b": 1}'}, {"name": "press", "arguments": "{}"}]
    assert used == Usage(7, 0, 3)


@pytest.mark.parametrize(
    "said",
    [
        '{"error":{"code":400,"message":"request (14836 tokens)","type":"exceed_context_size_error"}}',
        "This model's maximum context length is 8192 tokens. However, your request has 9000 input tokens.",
        "Input length (9000) exceeds model's maximum context length (8192).",
        "The decoder prompt (length 9000) is longer than the maximum model length of 8192.",
        '{"error": {"code": "context_length_exceeded"}}',
    ],
)
async def test_a_prompt_that_is_too_long_is_told_apart(said):
    engine = answered_by(VLLM("https://a", "m"), lambda _: httpx.Response(400, text=said))
    with pytest.raises(TooMuch):
        [part async for part in engine.stream([], [])]


async def test_an_answer_that_is_cut_off_is_not_taken_for_a_whole_one():
    text = lines(delta(content="I will"), end="")
    engine = answered_by(VLLM("https://a", "m"), lambda _: httpx.Response(200, text=text))
    with pytest.raises(Unavailable, match="broke off"):
        [part async for part in engine.stream([], [])]


async def test_a_slow_computer_gets_the_time_it_needs(monkeypatch):
    monkeypatch.setattr(engines, "SILENCE", 0.1)

    async def slow():
        await engines.asyncio.sleep(0.4)
        yield lines(delta(content="Here.")).encode()

    engine = answered_by(engines.LlamaCpp("http://a", "m"), lambda _: httpx.Response(200, content=slow()))
    engine.silence = 5
    assert await anext(engine.stream([], [])) == "Here."


async def test_a_server_that_only_keeps_the_line_open_is_given_up(monkeypatch):
    monkeypatch.setattr(engines.ModelServer, "silence", 0.2)

    async def comments():
        while True:
            yield b": PROCESSING\n\n"
            await engines.asyncio.sleep(0.02)

    engine = answered_by(VLLM("https://a", "m"), lambda _: httpx.Response(200, content=comments()))
    with pytest.raises(Unavailable, match="silent"):
        [part async for part in engine.stream([], [])]


@pytest.mark.parametrize(
    "status, kind, told",
    [
        (400, EngineError, True),
        (402, EngineError, False),
        (429, Unavailable, False),
        (503, Starting, False),
    ],
)
async def test_what_a_server_says_about_our_account_is_not_passed_on(status, kind, told):
    def refuse(_):
        return httpx.Response(status, text="account 123")

    def refuse_later(_):
        return httpx.Response(200, text=lines({"error": {"code": status, "message": "account 123"}}))

    for answer in (refuse, refuse_later):
        engine = answered_by(VLLM("https://a", "m"), answer)
        with pytest.raises(EngineError) as error:
            [part async for part in engine.stream([], [])]
        assert type(error.value) is kind
        assert ("account 123" in str(error.value)) is told


def by_mistral(request):
    """Refuses what the chat template of Ministral 3 refuses, in its words."""
    turn = 0
    for message in json.loads(request.content)["messages"]:
        if message["role"] == "user" or (message["role"] == "assistant" and not message.get("tool_calls")):
            if (message["role"] == "user") != (turn % 2 == 0):
                return httpx.Response(500, text="conversation roles must alternate user and assistant roles")
            turn += 1
    return httpx.Response(200, text=lines(delta("stop", content="ok")))


async def test_a_model_that_wants_turns_gets_them():
    def says(role, *words, **more):
        return {"role": role, "content": [{"type": "text", "text": word} for word in words], **more}

    call = {"id": "1", "type": "function", "function": {"name": "press", "arguments": "{}"}}
    calling = {"role": "assistant", "content": "", "tool_calls": [call]}
    result = {"role": "tool", "tool_call_id": "1", "content": "done"}
    told = {"role": "system", "content": "Help."}
    answer = {"role": "assistant", "content": "Yes."}
    engine = answered_by(LlamaCpp("http://127.0.0.1:1", "m"), by_mistral)
    talks = (
        [told, says("user", "a"), says("user", "b", "c")],
        [told, says("user", "a"), calling, result, says("user", "b")],
        [told, says("user", "a"), answer, calling, result, calling, result, answer, says("user", "b")],
        [told, says("user", "a"), calling, result, says("user", "b"), says("user", "c"), calling, result],
    )
    with pytest.raises(InTurns):
        [part async for part in engine.stream(talks[0], [])]
    for talk in talks:
        before = json.dumps(talk)
        assert [part async for part in engine.stream(talk, [])] == ["ok"]
        assert json.dumps(talk) == before
    joined = engine._request(talks[0], "", "")["messages"][1:]
    assert joined == [says("user", "a", "b", "c")]


async def test_a_model_that_wants_something_else_is_not_asked_forever():
    engine = answered_by(
        LlamaCpp("http://127.0.0.1:1", "m"), lambda _: httpx.Response(500, text="roles must alternate")
    )
    for kind in (InTurns, EngineError):
        with pytest.raises(kind) as e:
            [part async for part in engine.stream([{"role": "user", "content": "a"}], [])]
    assert not isinstance(e.value, Unavailable)


async def test_a_model_that_sleeps_is_woken_once_for_everyone(monkeypatch):
    monkeypatch.setattr(engines.asyncio, "sleep", lambda _, sleep=engines.asyncio.sleep: sleep(0))
    asked = []

    def starting(request):
        asked.append(request.url.path)
        if len(asked) == 2:
            raise httpx.ConnectError("not there yet")
        return httpx.Response(503 if len(asked) < 4 else 200)

    engine = answered_by(VLLM("https://a", "m"), starting)
    engine.wake()
    assert engine._waking is None  # it doesn't sleep
    engine.sleeps = True
    engine.wake()
    engine.wake()
    await engine._waking
    assert asked == ["/health"] * 4
    engine.wake()  # the next one who connects, perhaps hours later
    await engine._waking
    assert len(asked) == 5


def thinks_unless(kind):
    """Answers like a server with one of these chat templates, which were read on 2026-12-25."""

    def answer(request):
        body = json.loads(request.content)
        said = body.get("chat_template_kwargs", body)
        effort = said.get("reasoning_effort")
        known, quiet = {
            "qwen": (("xhigh", "medium", "low"), said.get("enable_thinking") is False),
            "minimax": ((effort,), said.get("thinking_mode") == "disabled"),
            "hy4": (("no_think", "high"), effort == "no_think"),
            "muse": (("low", "medium", "high", "xhigh"), False),
            "glm-5.3": ((effort,), False),
            "ollama": ((), said.get("think") is False),
            "ollama, always": ((), False),
            "openai's format": (("low", "high"), False),
        }[kind]
        if (effort and effort not in known) or said.get("think") == "low":
            return httpx.Response(400, text=f"Unsupported reasoning_effort: {effort}")
        if "ollama" in kind:
            thought = {"message": {"content": "", "thinking": "Hm."}, "done": False}
            end = {"message": {"content": "ok"}, "done": True, "done_reason": "stop"}
            return httpx.Response(200, text="\n".join(map(json.dumps, [thought] * (not quiet) + [end])))
        thought = [] if quiet else [delta(reasoning_content="Hm.")]
        return httpx.Response(200, text=lines(*thought, delta("stop", content="ok")))

    return answer


@pytest.mark.parametrize(
    ("server", "kind", "in_the_end", "always"),
    [
        (VLLM, "qwen", {}, False),
        (LlamaCpp, "minimax", {"thinking": False, "thinking_mode": "disabled"}, False),
        (VLLM, "hy4", {"reasoning_effort": "no_think"}, False),
        (VLLM, "muse", {"reasoning_effort": "low"}, True),
        (VLLM, "glm-5.3", {"reasoning_effort": "low"}, True),
        (Ollama, "ollama", {"think": False}, False),
        (Ollama, "ollama, always", {"think": False}, True),
        (OpenAIFormat, "openai's format", {"reasoning_effort": "low"}, True),
    ],
)
async def test_the_way_to_the_least_thinking_is_found(server, kind, in_the_end, always):
    engine = answered_by(server("http://127.0.0.1:1", "m"), thinks_unless(kind))
    for _ in range(10):
        with suppress(AskAgain):
            assert [part async for part in engine.stream([], []) if isinstance(part, str)] == ["ok"]
    expected = in_the_end if server in (Ollama, OpenAIFormat) else {"enable_thinking": False} | in_the_end
    assert engine.manner[0] == expected
    assert engine.always_thinks == always
    assert engine.thoughts == (engines.A_THOUGHT if always else 0)  # it needs room for it


@pytest.mark.parametrize(
    ("known", "in_the_end"),
    [
        (("none", "high"), {"reasoning_effort": "none"}),
        (("low", "high"), {"reasoning_effort": "low"}),
        ((), {}),
    ],
)
async def test_vllm_with_mistrals_own_tokenizer_is_asked_without_a_template(known, in_the_end):
    def answer(request):
        body = json.loads(request.content)
        if "chat_template_kwargs" in body:
            return httpx.Response(400, text="chat_template is not supported for Mistral tokenizers.")
        effort = body.get("reasoning_effort")
        if effort and effort not in known:
            return httpx.Response(400, text=f"reasoning_effort='{effort}' is not supported for this model")
        return httpx.Response(200, text=lines(delta("stop", content="ok")))

    engine = answered_by(VLLM("http://127.0.0.1:1", "m"), answer)
    before = engine.manner[0]
    for _ in range(4):
        with suppress(AskAgain):
            assert [part async for part in engine.stream([], []) if isinstance(part, str)] == ["ok"]
    assert engine._options("") == engine.manner[0] == in_the_end
    # A session that asked at the same time as the first one is told to ask again, too.
    late = engine.refusal(400, "chat_template is not supported for Mistral tokenizers.", before)
    assert isinstance(late, AskAgain)
    assert engine.manner[0] == in_the_end


async def test_a_mistral_model_that_always_thinks_is_kept_at_the_least_thinking():
    def answer(request):
        body = json.loads(request.content)
        if "chat_template_kwargs" in body:
            return httpx.Response(400, text="chat_template is not supported for Mistral tokenizers.")
        if body.get("reasoning_effort") == "none":  # NemoChonk Nano thinks twice as long without any setting
            return httpx.Response(400, text="reasoning_effort='none' is not supported for this model")
        return httpx.Response(200, text=lines(delta(reasoning_content="Hm."), delta("stop", content="ok")))

    engine = answered_by(VLLM("http://127.0.0.1:1", "m"), answer)
    for _ in range(5):
        with suppress(AskAgain):
            assert [part async for part in engine.stream([], []) if isinstance(part, str)] == ["ok"]
    assert engine._options("")["reasoning_effort"] == "low"
    assert engine.always_thinks
    assert engine.thoughts == engines.A_THOUGHT


async def test_a_model_that_was_given_thoughts_is_asked_no_differently_when_it_has_them():
    engine = answered_by(VLLM("http://127.0.0.1:1", "m"), thinks_unless("glm-5.3"))
    engine.thoughts = 60
    before = engine.manner
    [part async for part in engine.stream([], [])]
    assert engine.manner == before


async def test_a_server_that_takes_no_way_at_all_is_asked_without_one():
    def refuses(request):
        for one in {"reasoning", "reasoning_effort"} & json.loads(request.content).keys():
            return httpx.Response(400, text=f"Unknown parameter: '{one}'")
        return httpx.Response(200, text=lines(delta("stop", content="ok")))

    engine = answered_by(OpenAIFormat("http://127.0.0.1:1", "m"), refuses)
    for _ in OpenAIFormat.ways:
        with pytest.raises(AskAgain):
            [part async for part in engine.stream([], [])]
    assert [part async for part in engine.stream([], [])] == ["ok"]


async def test_two_sessions_that_notice_a_thought_at_once_change_the_way_once():
    engine = VLLM("http://127.0.0.1:1", "m")
    way = engine.manner[0]
    engine._it_thought(way)
    engine._it_thought(way)
    assert engine.manner[0] is VLLM.ways[1]


@pytest.mark.parametrize("cut", [1, 5, 100])
async def test_a_thought_that_the_server_shows_is_noticed(cut):
    """vLLM without a --reasoning-parser. The start of the thought is in the prompt, so only its end comes."""
    written = "The button is blue.</think>\nDone."
    parts = [delta(content=written[i : i + cut]) for i in range(0, len(written), cut)]
    engine = answered_by(VLLM("http://127.0.0.1:1", "m"), lambda _: httpx.Response(200, text=lines(*parts)))
    text = "".join([part async for part in engine.stream([], [])])
    assert "</think>" not in text
    assert engine.shows_thoughts
    assert engine.manner[0] is VLLM.ways[1]


async def test_a_model_that_thinks_in_its_answer_gets_to_think_openly():
    """LFM3 on llama.cpp. Its template closes the thought in the prompt, and the model writes one all the same."""

    def lfm3(request):
        if json.loads(request.content)["chat_template_kwargs"].get("enable_thinking"):
            return httpx.Response(
                200, text=lines(delta(reasoning_content="Hm."), delta("stop", content="ok"))
            )
        return httpx.Response(200, text=lines(delta(content="Hm."), delta("stop", content="</think>ok")))

    engine = answered_by(LlamaCpp("http://127.0.0.1:1", "m"), lfm3)
    said = [[part async for part in engine.stream([], []) if isinstance(part, str)] for _ in range(7)]
    assert said[0] == ["Hm.", "ok"]
    assert said[-1] == ["ok"]


async def test_a_model_that_repeats_its_call_may_write_only_one():
    """GLM-4.6V-Flash on llama.cpp, which lets it write nothing but calls behind a call."""

    def glm(request):
        one = json.loads(request.content).get("parallel_tool_calls") is False
        call = [
            {"index": i, "function": {"name": "press", "arguments": "{}"}} for i in range(1 if one else 9)
        ]
        return httpx.Response(200, text=lines(delta("tool_calls" if one else "length", tool_calls=call)))

    engine = answered_by(LlamaCpp("http://127.0.0.1:1", "m"), glm)
    press = {"name": "press", "description": "", "parameters": {"type": "object", "properties": {}}}
    for _ in range(2):
        parts = [part async for part in engine.stream([], [press])]
        assert parts[-1] == [{"name": "press", "arguments": "{}"}]
    assert len(parts) == 2  # the second time it wrote only one


@pytest.mark.parametrize("ask", ["stream", "read_ahead", "complete"])
async def test_a_picture_gets_the_room_of_a_session_that_has_ended(ask):
    """As llama.cpp b13636 behaves with `--kv-unified`: it clears an idle place for text, but not for a picture."""
    ended = [True]

    def crowded(request):
        body = json.loads(request.content or "{}")
        if request.url.path == "/completion" and isinstance(body["prompt"], str):
            ended.clear()  # this prompt is now in the place of the ended session
        elif ended and request.method == "POST" and request.url.path != "/apply-template":
            error = {"code": 500, "message": "failed to process mtmd chunk", "type": "server_error"}
            return httpx.Response(500, json={"error": error})
        if body.get("stream"):
            return httpx.Response(200, text=lines(delta("stop", content="Hi.")))
        return httpx.Response(200, json={"choices": [{"message": {"content": "Hi."}}]})

    engine = answered_by(LlamaCpp("http://127.0.0.1:1", "m"), crowded)

    async def tried():
        if ask == "stream":
            return [part async for part in engine.stream([], [])]
        return await (engine.read_ahead([], []) if ask == "read_ahead" else engine.complete([], 9))

    with pytest.raises(Unavailable):  # and a session then asks again at once
        await tried()
    await tried()
    assert not ended


async def test_two_sessions_that_do_not_fit_together_are_told_so():
    error = {"code": 500, "message": "Context size has been exceeded.", "type": "server_error"}
    full = httpx.Response(500, json={"error": error})
    engine = answered_by(LlamaCpp("http://127.0.0.1:1", "m"), lambda _: full)
    with pytest.raises(Unavailable, match="no room for this session while another"):
        [part async for part in engine.stream([], [])]


async def test_an_answer_that_ends_like_a_thought_is_none():
    """GLM-4.6V-Flash closes a thought at the end of some answers, although it had none."""
    stray = httpx.Response(200, text=lines(delta(content="Done."), delta("stop", content="</think>")))
    engine = answered_by(LlamaCpp("http://127.0.0.1:1", "m"), lambda _: stray)
    before = engine.manner
    assert [part async for part in engine.stream([], [])] == ["Done."]
    assert engine.manner == before
    assert not engine.shows_thoughts


async def test_gemma_is_asked_again_when_only_empty_thoughts_came():
    asked = []

    def gemma(request):
        asked.append(json.loads(request.content))
        words = [delta(content="42.")] if "logit_bias" in asked[-1] else []
        used = {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 5}}
        return httpx.Response(200, text=lines(*words, delta("stop"), used))

    engine = answered_by(LlamaCpp("http://127.0.0.1:1", "m"), gemma)
    question = [{"role": "user", "content": [{"type": "text", "text": "What is 17 plus 25?"}]}]
    assert [part async for part in engine.stream(question, [])] == ["42.", Usage(18, 0, 10)]
    asked.clear()
    picture = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,A"}}]}]
    assert [part async for part in engine.stream(picture, [])] == [Usage(9, 0, 5)]  # there it means something
    assert len(asked) == 1


async def test_gemma_is_stopped_when_it_writes_nothing_but_empty_thoughts():
    asked = []

    def gemma(request):
        asked.append(json.loads(request.content))
        return httpx.Response(200, text=lines(delta("stop", content=None)))

    engine = answered_by(LlamaCpp("http://127.0.0.1:1", "m"), gemma)
    assert [part async for part in engine.stream([], [])] == []
    assert asked[0]["stop"] == ["<channel|><|channel>"]


def test_a_picture_is_written_as_json_only_once():
    picture = Media(type="image_url", image_url={"url": 'data:image/png;base64,AB"é'})
    body = {"messages": [{"role": "user", "content": [picture, {"type": "text", "text": "Hé"}, picture]}]}
    assert json.loads(as_json(body)) == body
    assert picture.written() is picture.written()
    picture["image_url"] = {"url": "data:image/png;base64,CD"}
    assert json.loads(as_json(body)) == body


async def test_a_connection_that_llama_cpp_is_about_to_close_is_not_used_again(monkeypatch):
    """It hangs up after 5 seconds. A request at that moment was lost, and the model seemed to be away."""
    assert LlamaCpp.kept_open < 5
    connections = 0

    async def serve(reader, writer):
        nonlocal connections
        connections += 1
        with suppress(asyncio.IncompleteReadError, ConnectionError):
            while await reader.readuntil(b"\r\n\r\n"):
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")

    server = await asyncio.start_server(serve, "127.0.0.1")
    port = server.sockets[0].getsockname()[1]
    monkeypatch.setattr(LlamaCpp, "kept_open", 0.1)
    engine = LlamaCpp(f"http://127.0.0.1:{port}", "a")
    await engine._http.get("/")
    await engine._http.get("/")
    assert connections == 1
    await asyncio.sleep(0.2)
    await engine._http.get("/")
    assert connections == 2
    await engine.close()
    server.close()
