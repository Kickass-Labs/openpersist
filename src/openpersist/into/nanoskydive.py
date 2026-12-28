"""NanoSkydive's requests in a live session of openpersist. `openpersist connect` puts this file beside its nano.py."""

import base64
import os
import time

from openpersist_chat import Failed, stream


def answer(model, system, text, image, deadline):
    """The same as `Model.stream`, for a model at <HTTP>/v1."""
    content = [{"type": "text", "text": text}]
    if image:
        url = "data:image/jpeg;base64," + base64.b64encode(image).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    key, about = os.environ.get("NANOSKYDIVE_API_KEY", ""), {}
    try:
        for piece in stream(messages, "<HTTP>/v1", "<MODEL>", key, model.max_tokens, about):
            if time.perf_counter() > deadline:
                raise Failed("the time limit came mid-reply")
            model.last.setdefault("t_first", time.perf_counter())
            yield piece
        used = about["usage"]
        model.last["finish"] = "length" if about["cut"] else "stop"
        model.last["usage"] = {
            "prompt_tokens": used.get("input_tokens"),
            "completion_tokens": used.get("output_tokens"),
        }
    finally:
        model.last["t_end"] = time.perf_counter()
