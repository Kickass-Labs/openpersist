"""Line's requests to its model: the loop with tools, its answers in JSON, and where to click on a picture."""

import asyncio
import base64
import os
import sys
from pathlib import Path

os.environ |= {
    "COMPAT_BASE_URL": os.environ["OPENPERSIST_SERVER"].replace("ws", "http", 1) + "/v1",
    "COMPAT_API_KEY": "key",
    "COMPAT_SMART_MODEL": "test",
    "COMPAT_FAST_MODEL": "test",
    "LLM_PROVIDERS": "compat",
    "DATA_DIR": os.environ["SETTINGS"],
}
sys.path.insert(0, f"{sys.argv[1]}/backend")
from app import agent
from app.llm import Image, llm, openpersist
from pydantic import BaseModel

press = {"name": "pc_click", "description": "Clicks.", "parameters": {"type": "object", "properties": {}}}
picture = base64.b64encode((Path(os.environ["FILES"]) / "frame.jpg").read_bytes()).decode()


class Where(BaseModel):
    x: int


async def main():
    [provider] = llm.providers
    talk = [{"role": "system", "content": "You are Line."}, {"role": "user", "content": "Press export"}]
    for _ in range(2):
        reply = await agent._chat(provider, talk, [{"type": "function", "function": press}])
        message = reply.choices[0].message
        print("SAID", message.content, message.tool_calls, reply.usage, flush=True)
        talk.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls or ():
            talk.append({"role": "tool", "tool_call_id": call.id, "content": "clicked"})
    assert message.content == "Exported."
    [sessions] = openpersist._sessions.values()
    assert len(sessions) == 1, "one connection is enough for a conversation"
    print("JSON", await llm.json("Find it.", "Export", Where, images=[Image(picture)]), flush=True)
    print("TEXT", await llm.text("Be short.", "Hello", tier="fast"), flush=True)
    print("FINISHED")


asyncio.run(main())
