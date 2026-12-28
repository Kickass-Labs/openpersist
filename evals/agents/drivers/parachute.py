"""Parachute's decisions, as its runs ask for them. It leaves an answer as soon as the plan is complete."""

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, f"{sys.argv[1]}/src")
from parachute import openpersist
from parachute.actions import instructions
from parachute.models import Decider, Reply

picture = (Path(os.environ["FILES"]) / "frame.jpg").read_bytes()


async def main():
    address = os.environ["OPENPERSIST_SERVER"].replace("ws", "http", 1) + "/v1"
    decider = Decider("chat", "test", address, api_key="key")
    for parts in (["Goal: export"], ["Goal: export", "The page now", picture]):
        reply = Reply()
        async for text in decider.stream(instructions("text", "chain"), parts, reply, max_output=500):
            print("TEXT", text, flush=True)
        print(reply, flush=True)
        assert reply.text.endswith("}") and reply.usage.input and reply.first_token_s
    print("--- left early", flush=True)
    stream = decider.stream(instructions("text", "chain"), ["Goal: a story"], Reply())
    await anext(stream)
    await stream.aclose()
    reply = Reply()
    assert "".join([t async for t in decider.stream("Help.", ["Go on"], reply)]) == '{"done": "Exported."}'
    await decider.aclose()
    sessions = [session for some in openpersist._sessions.values() for session in some]
    assert len(sessions) == 2, "one for its plans, and one for other rules"
    print("FINISHED")


asyncio.run(main())
