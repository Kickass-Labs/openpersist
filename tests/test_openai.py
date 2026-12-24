"""OpenAI's own Python package, pointed at this service."""

import asyncio
import json
from pathlib import Path

import pytest
from openai import AsyncOpenAI
from service import serving
from test_conversation import PRESS, Talker, press

from openpersist.server.engine import Usage

JS = Path(__file__).parent / "openai-js"


async def test_openais_package_works_with_only_the_address_changed(store, entry):
    door, key = entry
    engine = Talker(["Pressing."], [press("Export"), Usage(10, 0, 5)], ["Done."])
    async with serving(engine, store=store, app="", door=door) as url:
        base = url.replace("ws://", "http://").split("/realtime")[0]
        client = AsyncOpenAI(base_url=base, api_key=key or "none")
        assert [m.id async for m in client.models.list()] == ["test"]
        async with client.realtime.connect(model="test") as live:
            await live.session.update(
                session={
                    "type": "realtime",
                    "instructions": "Help.",
                    "tools": [PRESS],
                    "output_modalities": ["text"],
                }
            )
            content = [{"type": "input_text", "text": "Export it"}]
            await live.conversation.item.create(item={"type": "message", "role": "user", "content": content})
            await live.response.create()
            texts, seen = [], []
            async for event in live:
                seen.append(type(event).__name__)
                assert event.type != "error", event
                if event.type == "response.output_text.done":
                    texts.append(event.text)
                if event.type != "response.done":
                    continue
                calls = [item for item in event.response.output if item.type == "function_call"]
                for call in calls:
                    assert json.loads(call.arguments) == {"button": "Export"}
                    assert event.response.usage.total_tokens == 15
                    output = {"type": "function_call_output", "call_id": call.call_id, "output": "pressed"}
                    await live.conversation.item.create(item=output)
                if texts[-1] == "Done.":
                    break
                await live.response.create()
    assert texts == ["Pressing.", "Done."]
    assert "ConversationItemAdded" in seen and "ResponseFunctionCallArgumentsDoneEvent" in seen


@pytest.mark.skipif(not (JS / "node_modules").exists(), reason="needs npm ci --prefix tests/openai-js")
async def test_openais_javascript_package_works_too(store, entry):
    door, key = entry
    engine = Talker(["Pressing.", press("Export")], ["Done."])
    async with serving(engine, store=store, app="", door=door) as url:
        # The package takes any address but ws:// to mean wss://, and this server has no certificate.
        base = url.split("/realtime")[0]
        node = await asyncio.create_subprocess_exec(
            "node", JS / "talk.js", base, key or "none", stdout=asyncio.subprocess.PIPE
        )
        async with asyncio.timeout(20):
            printed, _ = await node.communicate()
    assert json.loads(printed) == {"texts": ["Pressing.", "Done."], "calls": [{"button": "Export"}]}
