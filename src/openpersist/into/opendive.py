"""The online hand-off of sahilmahendrakar's OpenDive in a live session of openpersist. `openpersist connect` puts this
file beside its openai_responses.py, which asks with OpenAI's Responses, and gives it `opened` in the place of urlopen.
"""

import io
import json
from urllib.error import HTTPError
from urllib.request import urlopen

from .openpersist import free_calls
from .openpersist_chat import Failed, from_thread

MOST = 4096  # tokens in one answer


def opened(request, timeout):
    address, _, asks = request.full_url.rpartition("/")
    if asks != "responses":
        return urlopen(request, timeout=timeout)
    key = request.get_header("Authorization", "").removeprefix("Bearer ")
    try:
        [response] = from_thread(_respond(address, key, json.loads(request.data)))
    except Failed as e:
        why = io.BytesIO(json.dumps({"error": {"message": str(e)}}).encode())
        raise HTTPError(request.full_url, e.status or 503, str(e), {}, why) from e
    event = {"type": f"response.{response['status']}", "response": response}
    return io.BytesIO(f"data: {json.dumps(event)}\n\n".encode())


async def _respond(address, key, body):
    messages = [{"role": "system", "content": body["instructions"]}, *map(_message, body["input"])]
    names = "name", "description", "parameters"
    tools = [{"function": {name: tool[name] for name in names}} for tool in body.get("tools", ())]
    session = free_calls(address, body["model"], key, messages)
    asked = {"messages": messages, "tools": tools}
    answer, text, output = session.ask(asked, min(body.get("max_output_tokens", MOST), MOST)), "", []
    try:
        async for chunk in answer:
            delta = chunk.choices[0].delta
            text += delta.content or ""
            for call in delta.tool_calls or ():
                output.append({"type": "function_call", "call_id": call.id, **vars(call.function)})
    finally:
        await answer.aclose()
    if text:
        said = [{"type": "output_text", "text": text}]
        output.insert(0, {"type": "message", "role": "assistant", "content": said})
    used = session.usage
    cached = (used.get("input_token_details") or {}).get("cached_tokens")
    yield {
        "status": "incomplete" if session.cut else "completed",
        "output": output,
        "usage": {
            "input_tokens": used.get("input_tokens"),
            "output_tokens": used.get("output_tokens"),
            "input_tokens_details": {"cached_tokens": cached},
        },
    }


def _message(item):
    if item["type"] == "function_call_output":
        return {"role": "tool", "tool_call_id": item["call_id"], "content": item["output"]}
    if item["type"] == "function_call":
        call = {"id": item["call_id"], "function": {"name": item["name"], "arguments": item["arguments"]}}
        return {"role": "assistant", "tool_calls": [call]}
    parts = []
    for part in item["content"]:
        if part["type"] == "input_image":
            parts.append({"type": "image_url", "image_url": {"url": part["image_url"]}})
        else:
            parts.append({"type": "text", "text": part["text"]})
    return {"role": item["role"], "content": parts}
