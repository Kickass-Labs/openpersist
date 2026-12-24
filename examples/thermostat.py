"""The smallest app: a model that can do something in your program.

python examples/thermostat.py             # or name another model at the end, such as gemma-4-12b
"""

import asyncio
import sys
from typing import Annotated

import openpersist

temperature = 18


async def set_temperature(degrees: Annotated[int, "Celsius", {"minimum": 5, "maximum": 30}]) -> str:
    """Sets the temperature of the room."""
    global temperature
    temperature = degrees
    return f"The room is set to {degrees} degrees."


async def main() -> None:
    async with openpersist.connect(
        sys.argv[1] if len(sys.argv) > 1 else "qwen3.5-9b",
        instructions="You look after a room. Answer in one short sentence.",
        tools=[set_temperature],
    ) as live:
        print(await live.ask(f"It is {temperature} degrees and I'm cold. Make it a little warmer."))
        print(f"The room is now set to {temperature}.")


asyncio.run(main())
