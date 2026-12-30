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
# Models that click more exactly when asked for pixels, by a part of the name without its signs. Others, such as Gemma 4,
# answer from 0 to 1000 whatever they are asked for. docs/models.md has the results.
IN_PIXELS = ("qwen435b", "inkling2small", "glm53flash", "ling33flash", "deepseekv41flash")
MOST_TEXT = 20_000  # characters of a result that a server takes


@dataclass(frozen=True)
class Tool:
    """A function with a JSON Schema of your own, for when the one made from its type hints is not enough."""

    name: str
    run: Callable[..., Awaitable | object]
    description: str = ""
    parameters: dict = field(default_factory=lambda: {"type": "object", "properties": {}})
    once: bool = False  # for each time that what it reports becomes true, see `once`
    background: bool = False  # runs beside everything else, see `background`
    aims: tuple[float, float] | None = (
        None  # the right and lower edge of the screen in its x and y, see `aims`
    )
    either: bool = (
        False  # whether the model may be asked for pixels instead, and what it says is then changed to `aims`
    )

    def describe(self) -> dict:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            **({"once": True} if self.once else {}),
        }

    def in_pixels(self, width: int, height: int) -> "Tool":
        """The same for a model that is asked for pixels of a picture this large."""
        properties = self.parameters["properties"]
        said = {name: properties[name] | about for name, about in _edges((width, height)).items()}
        return replace(self, parameters=self.parameters | {"properties": properties | said})

    def from_pixels(self, arguments: str, width: int, height: int) -> str:
        """What the function gets for a place in pixels. What is no place is left as it is."""
        try:
            values = json.loads(arguments)
            for name, edge, seen in zip(("x", "y"), self.aims, (width, height), strict=True):
                place = values[name] * edge / seen
                whole = self.parameters["properties"][name].get("type") == "integer"
                values[name] = round(place) if whole else place
        except (ValueError, TypeError, KeyError, ArithmeticError):
            return arguments
        return json.dumps(values)

    async def call(self, arguments: str, most: int = MOST_TEXT) -> str:
        """What the model is told, in at most so many characters. A failure is told too, so that it can try something else."""
        try:
            values = json.loads(arguments)
            result = await run(self.run, **values)
        except Exception as e:
            log.exception("the tool %s failed", self.name)
            return f"failed: {type(e).__name__}: {str(e)[:500]}"
        if result is None:
            return "ok"
        text = result if isinstance(result, str) else json.dumps(result, default=str)
        if len(text) > most:
            log.warning("%s returned %d characters; the model only gets the beginning", self.name, len(text))
            note = f"\n[cut off here: this is the beginning of {len(text)} characters]"
            text = text[: most - len(note)] + note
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
    known = tool(function)
    if known.background:
        raise TypeError(f"{known.name}: a function is marked with `once` or with `background`, not both")
    return replace(known, once=True)


def background(function: Callable | Tool) -> Tool:
    """For a function that takes long, such as a download, a search or a phone call.

    The model doesn't wait for it: it goes on seeing, hearing and calling your other functions, and is told what came of
    this one once it has ended.
    """
    known = tool(function)
    if known.once:
        raise TypeError(f"{known.name}: a function is marked with `once` or with `background`, not both")
    return replace(known, background=True)


def aims(function: Callable | Tool | None = None, *, size: tuple[float, float] | None = None):
    """For a function that does something at the place `x`, `y` of the screen, such as a click.

    It only runs if the screen still looks the same there as when the model decided. Otherwise the model is told, and
    looks again.

    Your function gets `x` and `y` from 0 to 1000. Models that do better with pixels are asked for those, unless you
    describe `x` or `y` yourself. With `size`, which is what `x` and `y` are at the right and at the lower edge, every
    model is asked for just that, and your function gets it as it is.
    """
    if function is None:
        return lambda function: aims(function, size=size)
    known = tool(function)
    properties = known.parameters.get("properties", {})
    if not {"x", "y"} <= properties.keys():
        raise TypeError(f"{known.name}: a function that aims needs x and y")
    either = size is None and not any("description" in properties[name] for name in ("x", "y"))
    size = tuple(size or (1000, 1000))
    said = {name: about | properties[name] for name, about in _edges(size).items()}
    parameters = known.parameters | {"properties": properties | said}
    return replace(known, parameters=parameters, aims=size, either=either)


def prefers_pixels(model: str) -> bool:
    name = "".join(filter(str.isalnum, model.lower()))
    return any(part in name for part in IN_PIXELS)


def _edges(size: tuple[float, float]) -> dict[str, dict]:
    edges = zip(("x", "y"), size, ("left", "top"), ("right", "bottom"), strict=True)
    return {
        name: {"description": f"0 at the {start} edge of the screen, {edge:g} at the {end} edge"}
        for name, edge, start, end in edges
    }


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
