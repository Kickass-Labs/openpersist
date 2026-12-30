# Agent frameworks

A framework that speaks OpenAI's Realtime format works with openpersist. Give it our address, and keep your agent as it is.

These examples use `openpersist up`. For [a server somewhere else](server.md#put-it-on-the-internet), use its address and key.

| Framework | Tested with |
| --- | --- |
| [OpenAI Agents SDK, Python](#openai-agents-sdk-python) | 0.30.0 |
| [OpenAI Agents SDK, JavaScript](#openai-agents-sdk-javascript) | 0.25.0 |
| [Pipecat](#pipecat) | 1.19.0 |
| [LiveKit Agents](#livekit-agents) | 1.9.7 |
| [Strands Agents](#strands-agents) | 1.71.0 |
| [LangChain's voice agent](#langchains-voice-agent) | da2fd6b |

Each one took a typed and a spoken request, called a function, and went on with the result.

They were tried with answers in text and the framework's text-to-speech. The server can also [speak by itself](protocol.md#speech-out), which we have not tried with them yet.

## OpenAI Agents SDK, Python

```python
runner = RealtimeRunner(agent)
session = await runner.run(
    model_config={"api_key": "none", "url": "ws://127.0.0.1:8080/v1/realtime?model=gemma-4-12b"}
)
```

## OpenAI Agents SDK, JavaScript

```js
const session = new RealtimeSession(agent, { transport: "websocket", model: "gemma-4-12b" });
await session.connect({
  apiKey: "none",
  url: "ws://127.0.0.1:8080/v1/realtime?model=gemma-4-12b",
});
```

## Pipecat

```python
llm = OpenAIRealtimeLLMService(
    api_key="none",
    base_url="ws://127.0.0.1:8080/v1/realtime",
    settings=OpenAIRealtimeLLMService.Settings(
        model="gemma-4-12b",
        session_properties=SessionProperties(output_modalities=["text"]),
    ),
)
```

`SessionProperties` is in `pipecat.services.openai.realtime.events`. For speech, put a text-to-speech service after `llm` in the pipeline.

## LiveKit Agents

```python
session = AgentSession(
    llm=openai.realtime.RealtimeModel(
        base_url="http://127.0.0.1:8080/v1",
        api_key="none",
        model="gemma-4-12b",
        modalities=["text"],
    )
)
```

The address starts with `http` here, or `https`. For speech, give the session a `tts`. LiveKit sends few pictures while nobody speaks. For an agent that watches, add `video_sampler=VoiceActivityVideoSampler(silent_fps=2)`, from `livekit.agents.voice`.

## Strands Agents

It has no setting for the address, so change it before you make the model:

```python
from strands.bidi.models.openai import realtime

realtime.OPENAI_REALTIME_URL = "ws://127.0.0.1:8080/v1/realtime"
model = realtime.OpenAIRealtimeModel(
    model_id="gemma-4-12b", transcription_model_id="whisper-1", api_key="none"
)
```

## LangChain's voice agent

From [react-voice-agent](https://github.com/langchain-ai/react-voice-agent):

```python
agent = OpenAIVoiceReactAgent(
    model="gemma-4-12b",
    openai_api_key="none",
    url="ws://127.0.0.1:8080/v1/realtime",
    instructions="Help with what is on the screen.",
    tools=tools,
)
```

It uses the event names of OpenAI's first version, and gets them. It passes on only sound, so read the text from `response.text.delta` in its code.

## Any other framework

Look for a setting called `base_url`, `url` or `endpoint` in its OpenAI Realtime model. What openpersist does differently from OpenAI is in [the connection](protocol.md#where-we-differ-from-openai).
