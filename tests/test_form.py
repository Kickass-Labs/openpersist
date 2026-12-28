"""What is the same in each call is not written again, and what the model says stays the same."""

import json
import re

import httpx
import pytest

from openpersist.server.engine import LlamaCpp, Unavailable, Usage
from openpersist.server.form import Form, form, value


def tool(name, **kinds):
    properties = {key: {"type": kind} for key, kind in kinds.items()}
    parameters = {"type": "object", "properties": properties, "required": list(kinds)}
    return {"name": name, "description": "", "parameters": parameters}


CLICK, WAIT = tool("click", x="integer", y="integer"), tool("click_nothing")


@pytest.mark.parametrize(
    ("raw", "printed"),
    [
        ("<|tool_call>call:click{x:5,y:51}<tool_call|>", ("click{x:", ",y:", "}<tool_call|>")),
        (
            "<tool_call>\n<function=click>\n<parameter=x>\n5\n</parameter>\n<parameter=y>\n51\n</parameter>\n</function>\n</tool_call>",
            (
                "click>\n<parameter=x>\n",
                "\n</parameter>\n<parameter=y>\n",
                "\n</parameter>\n</function>\n</tool_call>",
            ),
        ),
        ('[TOOL_CALLS]click[ARGS]{"x": 5, "y": 51}', ('click[ARGS]{"x": ', ', "y": ', "}")),
    ],
)
def test_a_form_has_all_but_the_values(raw, printed):
    made = form(raw, {"name": "click", "arguments": '{"x":5,"y":51}'}, CLICK)
    assert made.printed == printed
    assert made.opening + "5".join(printed[:2]) + "51" + printed[2] == raw


@pytest.mark.parametrize(
    ("raw", "arguments", "given"),
    [
        ('call:write{text:"hi"}', '{"text":"hi"}', tool("write", text="string")),
        ("call:click{x:5}", '{"x":5}', CLICK),  # y was left out
        ("call:click{y:5,x:51}", '{"y":5,"x":51}', CLICK),
        ("I click. call:click{x:5,y:51}", '{"x":5,"y":51}', CLICK),
        ("call:click{x:five,y:51}", '{"x":5,"y":51}', CLICK),
    ],
)
def test_a_call_that_is_not_regular_has_no_form(raw, arguments, given):
    assert form(raw, {"name": given["name"], "arguments": arguments}, given) is None


@pytest.mark.parametrize("limit", [{"enum": ["up", "down"]}, {"pattern": "^u"}, {"type": ["string", "null"]}])
def test_a_value_with_limits_is_left_to_a_whole_call(limit):
    move = tool("move", way="string")
    raw, call = "<call>move{way:<q>up<q>}", {"name": "move", "arguments": '{"way":"up"}'}
    assert form(raw, call, move)
    move["parameters"]["properties"]["way"] |= limit
    assert form(raw, call, move) is None


def test_a_text_goes_up_to_the_mark_behind_it():
    write = tool("write", text="string", times="integer")
    call = {"name": "write", "arguments": json.dumps({"text": 'say "write"\n<b>', "times": 2})}
    made = form('call:write{text:<|"|>say "write"\n<b><|"|>,times:2}', call, write)
    assert made.printed == ('write{text:<|"|>', '<|"|>,times:', "}")
    assert made.ends(0) == '<|"|>'
    in_xml = (
        "<function=write>\n<parameter=text>\na\n</parameter>\n<parameter=times>\n2\n</parameter>\n</function>"
    )
    made = form(in_xml, {"name": "write", "arguments": '{"text":"a","times":2}'}, write)
    assert made.ends(0) == "\n</parameter>"


def test_a_form_has_the_order_in_which_the_model_writes():
    light = tool("light", room="string", on="boolean")
    call = {"name": "light", "arguments": '{"on":true,"room":"hall"}'}
    made = form('call:light{on:true,room:<|"|>hall<|"|>}', call, light)
    assert made.printed == ("light{on:", ',room:<|"|>', '<|"|>}')
    assert made.blanks == (("on", "boolean"), ("room", "string"))


def test_only_what_belongs_in_a_blank_is_taken():
    assert [value("boolean", text) for text in ("true", " false", "maybe")] == [True, False, None]
    assert [value("integer", text) for text in ("12", "-3", "1.5", "")] == [12, -3, None, None]
    assert value("number", "1.5") == 1.5


class Server:
    """A llama.cpp whose model writes this. It counts one letter as a token."""

    def __init__(self, *writes):
        self.writes, self.asked, self.full, self.shown = list(writes), [], 0, 0
        self.timings = {}
        self.together = "(?!)"  # what it writes as one token

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        if request.url.path == "/props":
            return httpx.Response(200, json={"media_marker": "<__media_x__>"})
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "Q:"})
        if request.url.path == "/tokenize":
            pieces = re.findall(self.together + r"|.", body["content"], re.DOTALL)
            tokens = [{"id": ord(piece[0]), "piece": piece} for piece in pieces]
            return httpx.Response(200, json={"tokens": tokens})
        if request.url.path == "/completion":
            return self._goes_on(body)
        return self._whole(body)

    def _whole(self, body: dict) -> httpx.Response:
        raw, called = self.writes[0], []
        for name, given in re.findall(r"@(\w+)\((.*?)\)", raw):
            values = dict(part.split("=") for part in given.split(",") if part)
            values = {key: text.replace("<q>", '"') for key, text in values.items()}
            arguments = json.dumps({key: json.loads(text) for key, text in values.items()})
            called.append({"index": len(called), "function": {"name": name, "arguments": arguments}})
        if body.get("verbose"):
            self.shown += 1
            message = {"tool_calls": called} if "@" in raw else {"content": raw}
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": message}],
                    "__verbose": {"content": raw},
                    "timings": self.timings,
                },
            )
        self.full += 1
        delta = {"tool_calls": called} if "@" in raw else {"content": raw}
        event = {"choices": [{"delta": delta, "finish_reason": "stop"}]}
        return httpx.Response(200, text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n")

    def _goes_on(self, body: dict) -> httpx.Response:
        so_far = body["prompt"]["prompt_string"].removeprefix("Q:")
        self.asked.append(so_far)
        raw, events = self.writes[0], []
        assert raw.startswith(so_far)
        rest, wrote, how = raw[len(so_far) :], "", ""
        for i, letter in enumerate(rest[: body["n_predict"]]):
            if any(rest.startswith(end, i) for end in body.get("stop", ())):
                how = "word"
                break
            if i == 0 and (one := re.match(self.together, rest)):
                letter = one[0]
            if letter in "tf" and rest[:4] in ("true", "fals"):
                letter = "true" if letter == "t" else "false"
            events.append({"content": letter, "tokens": [ord(letter[0])], "stop": False})
            wrote += letter
        about = {"tokens_evaluated": 9, "tokens_predicted": len(events), "timings": {"prompt_n": 2}}
        events.append({"content": "", "stop": True, "stop_type": how or ("limit" if rest else "eos")} | about)
        return httpx.Response(200, text="".join(f"data: {json.dumps(event)}\n\n" for event in events))


async def says(engine, tools) -> tuple:
    parts = [part async for part in engine.stream([{"role": "user", "content": "Do it"}], tools)]
    for making in list(engine._making):
        await making
    calls = next((part for part in parts if isinstance(part, list)), [])
    return [(call["name"], json.loads(call["arguments"])) for call in calls], parts[-1]


async def engine_with(server) -> LlamaCpp:
    engine = LlamaCpp("http://llama", "model")
    await engine._http.aclose()
    engine._http = httpx.AsyncClient(transport=httpx.MockTransport(server), base_url="http://llama")
    engine.fills_in = True
    return engine


async def test_the_second_time_only_what_differs_is_written():
    server = Server("@look(ready=false)")
    engine, look = await engine_with(server), tool("look", ready="boolean")
    assert (await says(engine, [look]))[0] == [("look", {"ready": False})]
    server.writes = ["@look(ready=true)"]
    said, used = await says(engine, [look])
    assert said == [("look", {"ready": True})]
    assert server.asked == ["", "@look(ready="]
    assert used == Usage(9, 7, 2)
    assert server.full == 1


async def test_an_error_while_filling_in_is_tried_again():
    """llama.cpp begins its answer before it reads a picture, so what goes wrong comes as an event."""
    server = Server("@look(ready=true)")
    engine, look = await engine_with(server), tool("look", ready="boolean")
    await says(engine, [look])
    error = {"code": 500, "message": "failed to process mtmd chunk", "type": "server_error"}
    server._goes_on = lambda body: httpx.Response(200, text=f"data: {json.dumps({'error': error})}\n\n")
    with pytest.raises(Unavailable):
        await says(engine, [look])
    del server._goes_on
    room = server._goes_on
    asked = []

    def goes_on(body):
        asked.append(body["prompt"])
        return room(body) if isinstance(body["prompt"], dict) else httpx.Response(200, json={})

    server._goes_on = goes_on
    assert (await says(engine, [look]))[0] == [("look", {"ready": True})]
    assert isinstance(asked[0], str)  # first, room for the picture


async def test_with_a_small_model_that_guesses_only_yes_or_no_is_filled_in():
    server = Server("@look(ready=false)")
    server.timings = {"draft_n": 16, "draft_n_accepted": 12}
    engine, look = await engine_with(server), tool("look", ready="boolean")
    await says(engine, [look])
    await says(engine, [look])
    assert server.full == 1
    server.writes = ["@click(x=5,y=51)"]
    await says(engine, [CLICK])
    await says(engine, [CLICK])
    assert server.full == 3
    assert server.shown == 2  # and it isn't tried again


async def test_a_text_is_written_as_it_is():
    server = Server("@act(line=<q>click 5 6<q>)")
    engine, act = await engine_with(server), tool("act", line="string")
    await says(engine, [act])
    server.writes = ["@act(line=<q> type act, twice <q>)"]
    assert (await says(engine, [act]))[0] == [("act", {"line": " type act, twice "})]
    assert server.asked == ["", "@act(line=<q>", server.writes[0]]
    assert server.full == 1


async def test_the_model_still_chooses_between_functions():
    server = Server("@click(x=5,y=51)")
    engine = await engine_with(server)
    await says(engine, [CLICK, WAIT])
    server.writes = ["@click(x=7,y=8)"]
    assert (await says(engine, [CLICK, WAIT]))[0] == [("click", {"x": 7, "y": 8})]
    assert server.full == 1
    server.writes = ["@click_nothing()"]  # no form for this one yet
    assert (await says(engine, [CLICK, WAIT]))[0] == [("click_nothing", {})]
    assert server.full == 2
    assert (await says(engine, [CLICK, WAIT]))[0] == [("click_nothing", {})]
    assert server.full == 2


async def test_a_name_can_begin_in_the_middle_of_a_token():
    """Qwen writes "=open" as one token, and "=switch" as two. Behind a "=" alone it would only think of the second."""
    server = Server("<@switch()")
    server.together = "@open"
    engine, tools = await engine_with(server), [tool("switch"), tool("open")]
    await says(engine, tools)
    server.asked.clear()
    server.writes = ["<@open()"]
    assert (await says(engine, tools))[0] == [("open", {})]
    assert server.full == 1
    assert server.asked == ["", "<", "<@open()"]
    server.writes = ["<@switch()"]
    assert (await says(engine, tools))[0] == [("switch", {})]
    assert server.full == 1


async def test_functions_without_arguments_share_a_form():
    server = Server("@left()")
    engine, moves = await engine_with(server), [tool(name) for name in ("left", "right", "up", "down")]
    await says(engine, moves)
    for name in ("right", "up", "down", "left"):
        server.writes = [f"@{name}()"]
        assert (await says(engine, moves))[0] == [(name, {})]
    assert (server.full, server.shown) == (1, 1)


async def test_a_model_may_begin_its_call_in_two_ways():
    """Gemma 4 writes an empty thought before one that follows on a function's result."""
    server = Server("@left()")
    engine, moves = await engine_with(server), [tool(name) for name in ("left", "right")]
    await says(engine, moves)
    server.writes = ["<thought></thought>@right()"]
    assert (await says(engine, moves))[0] == [("right", {})]
    assert server.full == 2
    for writes in ("<thought></thought>@left()", "@right()", "<thought></thought>@right()"):
        server.writes = [writes]
        await says(engine, moves)
    assert (server.full, server.shown) == (2, 2)


async def test_an_empty_thought_can_end_in_words():
    """Gemma 4 12B thinks nothing before it says "Done", too. It was made to call something again and again instead."""
    server = Server("<thought></thought><call>@left()")
    server.together = "<[^<>]+>"
    engine, moves = await engine_with(server), [tool(name) for name in ("left", "right")]
    await says(engine, moves)
    server.writes = ["<thought></thought>Done"]
    assert (await says(engine, moves))[0] == []
    assert server.asked == ["", "<thought></thought>"]
    server.asked, server.writes = [], ["<thought></thought><call>@right()"]
    assert (await says(engine, moves))[0] == [("right", {})]
    assert server.full == 2


async def test_if_there_has_to_be_one_call_the_name_is_all_that_is_asked_for():
    server = Server("@left()")
    engine, moves = await engine_with(server), [tool(name) for name in ("left", "right", "up", "down")]
    talk = [{"role": "user", "content": "Do it"}]

    async def move(**options):
        server.asked = []
        parts = [part async for part in engine.stream(talk, moves, **options)]
        for making in list(engine._making):
            await making
        return next(part for part in parts if isinstance(part, list))[0]["name"], server.asked

    await move(must_call=True, one_call=True)
    server.writes = ["@up()"]
    assert await move(must_call=True, one_call=True) == ("up", ["@"])
    assert await move(one_call=True) == ("up", ["", "@"])
    assert await move() == ("up", ["", "@", "@up()"])
    talk.append({"role": "tool", "content": "ok"})  # what comes before a call may be another there
    assert await move(must_call=True, one_call=True) == ("up", ["", "@"])


async def test_functions_that_come_up_one_by_one_do_not_end_it():
    server = Server("@f0(x=1)")
    engine, tools = await engine_with(server), [tool(f"f{n}", x="integer") for n in range(8)]
    for n in range(8):
        server.writes = [f"@f{n}(x=1)"]
        await says(engine, tools)
    assert server.full == 8
    await says(engine, tools)
    assert server.full == 8


@pytest.mark.parametrize("instead", ["Hello", "@click(x=7,y=8)@click(x=1,y=2)"])
async def test_a_model_that_wants_something_else_is_asked_in_full(instead):
    server = Server("@click(x=5,y=51)")
    engine = await engine_with(server)
    await says(engine, [CLICK])
    server.writes = [instead]
    parts = [part async for part in engine.stream([{"role": "user", "content": "Do it"}], [CLICK])]
    assert server.full == 2
    if instead == "Hello":
        assert "Hello" in parts
    else:
        assert [
            json.loads(call["arguments"])["x"] for call in next(p for p in parts if isinstance(p, list))
        ] == [7, 1]


async def test_other_functions_need_another_form():
    server = Server("@look(ready=true)")
    engine = await engine_with(server)
    await says(engine, [tool("look", ready="boolean")])
    server.writes = ["@look(open=true)"]
    assert (await says(engine, [tool("look", open="boolean")]))[0] == [("look", {"open": True})]
    assert server.full == 2


def test_a_form_that_only_says_what_is_so():
    assert Form("look", "", ("", ""), (("ready", "boolean"),)).only_says_what_is_so
    assert not Form("click", "", ("", ""), (("x", "integer"),)).only_says_what_is_so


async def test_a_server_that_refuses_this_is_asked_in_full():
    class Old(Server):
        def _goes_on(self, body):
            return httpx.Response(400, json={"error": {"message": "no"}})

    server = Old("@look(ready=true)")
    engine, look = await engine_with(server), tool("look", ready="boolean")
    await says(engine, [look])
    assert (await says(engine, [look]))[0] == [("look", {"ready": True})]
    assert server.full == 2


async def test_a_yes_can_be_followed_by_another_call():
    server = Server("@look(ready=true)")
    engine, tools = await engine_with(server), [tool("look", ready="boolean"), CLICK]
    await says(engine, tools)
    server.writes = ["@look(ready=true)@click(x=1,y=2)"]
    assert (await says(engine, tools))[0] == [("look", {"ready": True}), ("click", {"x": 1, "y": 2})]


async def test_one_function_that_can_have_no_form_leaves_all_of_them_in_full():
    """Freefall's sessions waited with a simple function, and paid for it each time that they did something."""
    step = tool("step", line="string", why="string")
    step["parameters"]["required"] = ["line"]
    server = Server("@click_nothing()")
    engine = await engine_with(server)
    for _ in range(3):
        await says(engine, [WAIT, step])
    assert (server.full, server.asked, server.shown) == (3, [], 0)


async def test_a_model_that_wants_something_else_again_and_again_is_not_asked_in_vain():
    server = Server("@click(x=5,y=51)")
    engine = await engine_with(server)
    await says(engine, [CLICK])
    server.writes = ["Hello"]
    for _ in range(6):
        await says(engine, [CLICK])
    assert (server.full, len(server.asked)) == (7, 3)
