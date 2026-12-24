import json

import httpx
import pytest

from openpersist import actions
from openpersist.server import engine as engines
from openpersist.server.engine import (
    VLLM,
    EngineError,
    InklingOnVLLM,
    Piece,
    Starting,
    TooMuch,
    Unavailable,
    Usage,
    grammar,
)


def test_grammar_for_llama_cpp():
    """Checked by hand against llama-server b13636, which accepts the full pattern and keeps to it."""
    assert grammar(r'\{"a": (?:up|down)\}|x[^"\\\n]{1,200}') == (
        r'root ::= "{\"a\": " ( "up" | "down" ) "}" | "x" [^"\\\n]{1,200}'
    )
    assert grammar(actions.NOTE) == r"root ::= [^ \n{}] [^\n{}]{14,399}"
    assert grammar(actions.pattern()).startswith(r'root ::= "{\"action\": \"left_click\", ')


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
    """Checked by hand with xgrammar 0.2.9, which vLLM 0.35.0 uses: it takes an action or a note, and no thinking."""
    engine = InklingOnVLLM("https://example.com", "m")
    for pattern, kind in ((actions.pattern(), "regex"), (None, "any_text")):
        options = engine._options(pattern, "acme")
        assert options["cache_salt"] == "acme"
        assert options["chat_template_kwargs"] == {"reasoning_effort": "none"}
        [start, text, answer, end] = json.loads(options["structured_outputs"]["structural_tag"])["format"][
            "elements"
        ]
        assert [m["token"] for m in (start, text, end)] == [200001, 200004, 200010]
        assert answer["type"] == kind
        assert answer.get("pattern") == pattern


def test_a_key_is_never_sent_unencrypted():
    with pytest.raises(ValueError, match="https"):
        VLLM("http://example.com", "m", key="secret")


@pytest.mark.parametrize(
    "written, passed_on",
    [
        ("<|channel>thought\n<channel|>Done.", "Done."),
        ("<|channel>thought\nThe button is blue.<channel|>\nDone.", "Done."),
        ("Yes. <|channel>thought\n<channel|>Done.", "Yes. Done."),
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


TOOL = {"name": "press", "description": "", "parameters": {"type": "object", "properties": {}}}


def answered_by(engine, answer):
    engine._http._transport, engine._http._mounts = httpx.MockTransport(answer), {}
    return engine


def lines(*events, end="data: [DONE]\n\n"):
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events) + end


def delta(finish=None, **delta):
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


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
