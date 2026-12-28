"""Steelman's open-skydive: its own conversation and its own model client. Its record of a session is ours."""

import asyncio
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

sys.path.insert(0, f"{sys.argv[1]}/src")
from open_skydive.agent import openpersist_chat
from open_skydive.agent.conversation import Conversation
from open_skydive.agent.model import Model, Purpose
from pydantic import SecretStr

picture = (Path(os.environ["FILES"]) / "frame.jpg").read_bytes()
settings = SimpleNamespace(
    openai_base_url=os.environ["OPENPERSIST_SERVER"].replace("ws", "http", 1) + "/v1",
    openai_api_key=SecretStr("key"),
    openai_model="test",
    openai_model_params={},
    model_retries=2,
)


async def main():
    model = Model(settings, MagicMock())
    talk = Conversation("You drive a Mac.", {"type": "object"})
    for request in ("Press the export button", "Press it again"):
        print("---", request, flush=True)
        talk.add_user(request, None)
        grown = []

        async def heard(text, grown=grown):
            grown.append(text)

        reply = await model.complete(talk.messages("The screen now:", picture), Purpose.TURN, heard)
        print(grown, reply, flush=True)
        assert grown[-1] == reply.text and reply.text.endswith("}") and len(grown) > 1
        talk.add_reply(reply, "The screen then")
    print("SUMMARY", await model.summarize([{"role": "user", "content": "Export"}]), flush=True)
    print(await model.read_verdict("Export it?", "Yes, and close it"), flush=True)
    await model.aclose()
    assert sum(len(chats) for chats in openpersist_chat._chats.values()) == 1, "one connection is enough"
    print("FINISHED")


asyncio.run(main())
