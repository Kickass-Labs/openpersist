"""The requests of Steelman's open-skydive in a live session of openpersist. `openpersist connect` puts this file beside
its model.py. It asks with OpenAI's Responses, and wants an object in JSON every time.
"""

import json

from .openpersist_chat import Failed, free_chat  # noqa: F401 - model.py takes both from here


async def respond(address, key, body, on_text):
    chat = free_chat(address, body["model"], key)
    # What a model thought is only for the one that thought it.
    messages = [_message(item) for item in body["input"] if "role" in item]
    answer, text = chat.ask(messages, body.get("max_output_tokens", 4096)), ""
    try:
        async for piece in answer:
            before, text = _object(text), text + piece
            if on_text and _object(text) != before:
                await on_text(_object(text))
    finally:
        await answer.aclose()
    used = chat.usage
    cached = (used.get("input_token_details") or {}).get("cached_tokens")
    return {
        "status": "incomplete" if chat.cut else "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": _object(text) or text}]}],
        "usage": {
            "input_tokens": used.get("input_tokens"),
            "output_tokens": used.get("output_tokens"),
            "input_tokens_details": {"cached_tokens": cached},
        },
    }


def _object(text):
    """Without the ``` that many open models put around JSON."""
    if (start := text.find("{")) < 0:
        return ""
    try:
        return text[start : json.JSONDecoder().raw_decode(text, start)[1]]
    except ValueError:  # there is more to come
        return text[start:]


def _message(item):
    if isinstance(item["content"], str):
        return item
    parts = []
    for part in item["content"]:
        if part["type"] == "input_image":
            parts.append({"type": "image_url", "image_url": {"url": part["image_url"]}})
        else:
            parts.append({"type": "text", "text": part["text"]})
    return {"role": item["role"], "content": parts}
