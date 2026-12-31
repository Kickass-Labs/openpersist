"""Freefall's planner in a live session of openpersist. `openpersist connect freefall` puts this file into Freefall, and
into the agents that grew out of it, in the place of the one that opens a new connection for every step.
"""

import base64

from .base import ProviderError, StreamTiming
from .openpersist_chat import Failed, free_chat

# These click better in pixels. The others answer from 0 to 1000, even when they are asked for pixels. The same names as in
# openpersist's client/tools.py, which isn't here.
IN_PIXELS = ("qwen435b", "inkling2small", "glm53flash", "ling33flash", "deepseekv41flash")


class OpenAIRealtime:
    supports_images = True
    supports_audio_in = False  # it writes down what you say by itself

    def __init__(self, model, *, api_key=None, base_url):
        self.model, self.name = model, f"openai-realtime:{model}"
        name = "".join(filter(str.isalnum, model.lower()))
        self.coordinate_space = "pixels" if any(part in name for part in IN_PIXELS) else "norm1000"
        self.address, self.api_key = base_url, api_key

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.timing = timing = StreamTiming()
        chat = free_chat(self.address, self.model, self.api_key or "")
        asked = [{"role": message.role, "content": message.content} for message in messages]
        if images:
            pictures = [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64.b64encode(image.jpeg).decode('ascii')}"
                    },
                }
                for image in images
            ]
            text = asked.pop()["content"] if asked and asked[-1]["role"] == "user" else ""
            asked.append({"role": "user", "content": [{"type": "text", "text": text}, *pictures]})
        answer = chat.ask(asked, max_tokens)
        try:
            async for piece in answer:
                timing.mark_headers()
                timing.mark_token()
                yield piece
        except Failed as e:
            error = ProviderError(str(e))
            error.status = e.status
            raise error from e
        finally:
            await answer.aclose()
        timing.mark_done()
        timing.input_tokens = chat.usage.get("input_tokens")
        timing.output_tokens = chat.usage.get("output_tokens")
        timing.truncated = chat.cut


def create(model, config):
    return OpenAIRealtime(model, api_key=config.api_key("openai"), base_url=config.base_url("openai"))
