"""Turns Python functions into tools that a model can call."""

import asyncio
import inspect
import json
import logging
import types
import typing
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace

log = logging.getLogger(__name__)

PLAIN = {str: "string", int: "integer", float: "number", bool: "boolean", dict: "object", list: "array"}
MOST_TEXT = 20_000  # characters of a result that a server takes


@dataclass(frozen=True)
class Tool:
    """A function with a JSON Schema of your own, for when the one made from its type hints is not enough."""

    name: str
    run: Callable[..., Awaitable | object]
    description: str = ""
    parameters: dict = field(default_factory=lambda: {"type": "object", "properties": {}})
    once: bool = False  # for each time that what it reports becomes true, see `once`
    background: bool = False  # whether the session goes on while it runs, see `background`
    aims: tuple[float, float] | None = (
        None  # the right and lower edge of the screen in its x and y, see `aims`
    )

    def __post_init__(self):
        if self.once and self.background:
            raise TypeError(f"{self.name} can't be both once and background")

    def describe(self) -> dict:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            **({"once": True} if self.once else {}),
            **({"background": True} if self.background else {}),
        }

    async def call(self, arguments: str) -> str:
        """What the model is told. A failure is told too, so that it can try something else."""
        try:
            values = json.loads(arguments)
            result = await run(self.run, **values)
        except Exception as e:
            log.exception("the tool %s failed", self.name)
            return f"failed: {type(e).__name__}: {str(e)[:500]}"
        if result is None:
            return "ok"
        text = result if isinstance(result, str) else json.dumps(result, default=str)
        if len(text) > MOST_TEXT:
            log.warning("%s returned %d characters; the model only gets the beginning", self.name, len(text))
            note = f"\n[cut off here: this is the beginning of {len(text)} characters]"
            text = text[: MOST_TEXT - len(note)] + note
        return text


async def run(function: Callable, **values):
    """Runs an ordinary function in a thread, so that slow code does not hold up the session."""
    if inspect.iscoroutinefunction(function):
        return await function(**values)
    result = await asyncio.to_thread(function, **values)
    return await result if inspect.isawaitable(result) else result


def tool(function: Callable | Tool) -> Tool:
    """The docstring tells the model what the function is for, and the type hints what it takes.

    `Annotated[int, "0 is the left edge", {"minimum": 0}]` adds a description and more of JSON Schema.
    """
    if isinstance(function, Tool):
        return function
    hints = typing.get_type_hints(function, include_extras=True)
    properties, required = {}, []
    for name, parameter in inspect.signature(function).parameters.items():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD, parameter.POSITIONAL_ONLY):
            raise TypeError(f"{function.__name__}: {parameter} can't be given by a model")
        if name not in hints:
            raise TypeError(f"{function.__name__}: {name} needs a type hint")
        properties[name] = _schema(hints[name])
        if parameter.default is parameter.empty:
            required.append(name)
    parameters = {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }
    return Tool(function.__name__, function, inspect.getdoc(function) or "", parameters)


def once(function: Callable | Tool) -> Tool:
    """For a function that reports something the model sees, such as that someone is at the door.

    It is called once each time that becomes true, and again only after it was not true for a second.
    """
    return replace(tool(function), once=True)


def background(function: Callable | Tool) -> Tool:
    """For a function that takes long, such as one that writes a report.

    The user can go on talking while it runs, also with other functions. When it is done, the model says so by itself.
    """
    return replace(tool(function), background=True)


def aims(function: Callable | Tool | None = None, *, size: tuple[float, float] = (1000, 1000)):
    """For a function that does something at the place `x`, `y` of the screen, such as a click.

    It only runs if the screen still looks the same there as when the model decided. Otherwise the model is told, and
    looks again. `size` is what `x` and `y` are at the right and at the lower edge.
    """
    if function is None:
        return lambda function: aims(function, size=size)
    known = tool(function)
    properties = known.parameters.get("properties", {})
    if not {"x", "y"} <= properties.keys():
        raise TypeError(f"{known.name}: a function that aims needs x and y")
    edges = zip(("x", "y"), size, ("left", "top"), ("right", "bottom"), strict=True)
    said = {
        name: {"description": f"0 at the {start} edge of the screen, {edge:g} at the {end} edge"}
        | properties[name]
        for name, edge, start, end in edges
    }
    parameters = known.parameters | {"properties": properties | said}
    return replace(known, parameters=parameters, aims=tuple(size))


def _schema(hint) -> dict:
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin is typing.Annotated:
        schema = _schema(args[0])
        for extra in args[1:]:
            schema |= {"description": extra} if isinstance(extra, str) else dict(extra)
        return schema
    if origin is typing.Literal:
        return {"enum": list(args)}
    if origin in (typing.Union, types.UnionType):
        return {"anyOf": [_schema(arg) for arg in args]}
    if origin is list:
        return {"type": "array", "items": _schema(args[0])}
    if hint is type(None):
        return {"type": "null"}
    if (origin or hint) in PLAIN:
        return {"type": PLAIN[origin or hint]}
    raise TypeError(f"{hint} has no JSON Schema here; use a Tool with your own")
