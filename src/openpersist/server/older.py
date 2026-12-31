"""Apps written for the first version of OpenAI's Realtime API, whose settings and events had other names.

Many still send their settings that way, so those are always understood. Only an app that says so with the header
`OpenAI-Beta: realtime=v1` gets the events under their old names too.
"""

FORMATS = {
    "pcm16": {"type": "audio/pcm", "rate": 24_000},
    "g711_ulaw": {"type": "audio/pcmu"},
    "g711_alaw": {"type": "audio/pcma"},
}
LISTENING = {
    "input_audio_format": "format",
    "turn_detection": "turn_detection",
    "input_audio_transcription": "transcription",
    "input_audio_noise_reduction": "noise_reduction",
}
RENAMED = {"modalities": "output_modalities", "max_response_output_tokens": "max_output_tokens"}
SPEAKING = {"output_audio_format": "format", "voice": "voice", "speed": "speed"}
EVENTS = {
    "conversation.item.added": "conversation.item.created",
    "response.output_text.delta": "response.text.delta",
    "response.output_text.done": "response.text.done",
    "response.output_audio.delta": "response.audio.delta",
    "response.output_audio.done": "response.audio.done",
    "response.output_audio_transcript.delta": "response.audio_transcript.delta",
    "response.output_audio_transcript.done": "response.audio_transcript.done",
}
UNKNOWN_THEN = {"conversation.item.done"}


def settings(asked: dict) -> dict:
    """The settings of a session or an answer under today's names. Those that are there already win."""
    now = {
        name: value
        for name, value in asked.items()
        if name not in LISTENING | RENAMED and name not in SPEAKING
    }
    for old, new in RENAMED.items():
        if old in asked:
            now.setdefault(new, asked[old])
    if isinstance(now.get("tools"), list):
        now["tools"] = [_tool(tool) for tool in now["tools"]]
    listening = {new: asked[old] for old, new in LISTENING.items() if old in asked}
    if isinstance(form := listening.get("format"), str):
        listening["format"] = FORMATS.get(form, {"type": form})
    speaking = {new: asked[old] for old, new in SPEAKING.items() if asked.get(old) is not None}
    if isinstance(form := speaking.get("format"), str):
        speaking["format"] = FORMATS.get(form, {"type": form})
    for way, then in (("input", listening), ("output", speaking)):
        audio = now.get("audio") or {}
        if then and isinstance(audio, dict) and isinstance(audio.get(way) or {}, dict):
            now["audio"] = audio | {way: then | (audio.get(way) or {})}
    return now


def _tool(tool):
    """Some put a function's name one level deeper, as in chat completions."""
    if isinstance(tool, dict) and isinstance(tool.get("function"), dict) and "name" not in tool:
        return {"type": "function", **tool["function"]}
    return tool


def event(type: str, fields: dict) -> tuple[str, dict] | None:
    """The event as it was called then, or None if there was none."""
    if type in UNKNOWN_THEN:
        return None
    if type in ("session.created", "session.updated"):
        fields = fields | {"session": _session(fields["session"])}
    return EVENTS.get(type, type), fields


def _session(session: dict) -> dict:
    listening, speaking = session["audio"]["input"], session["audio"].get("output", {})
    return session | {
        "object": "realtime.session",
        "modalities": ["text", "audio"] if "audio" in session["output_modalities"] else ["text"],
        "input_audio_format": "pcm16",
        **({"output_audio_format": "pcm16", "voice": speaking["voice"]} if speaking else {}),
        "input_audio_transcription": listening["transcription"],
        "turn_detection": listening["turn_detection"],
        "max_response_output_tokens": session["max_output_tokens"],
    }
