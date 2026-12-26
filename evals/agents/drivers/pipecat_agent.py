"""Pipecat's own service for OpenAI Realtime, in a pipeline with one function."""

import asyncio
import os
from pathlib import Path

from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    EndFrame,
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    LLMRunFrame,
    LLMTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.openai.realtime.events import SessionProperties
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService

FILES = Path(os.environ["FILES"])
said = asyncio.Queue()


class Listener(FrameProcessor):
    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMTextFrame):
            print("TEXT", frame.text, flush=True)
            said.put_nowait(frame.text)
        if isinstance(frame, LLMFullResponseEndFrame):
            print("END", flush=True)
        await self.push_frame(frame, direction)


async def press(params):
    print("ACT", params.arguments, flush=True)
    await params.result_callback("pressed")


async def main():
    settings = OpenAIRealtimeLLMService.Settings(
        model="test",
        session_properties=SessionProperties(
            instructions="Press what you are asked to.", output_modalities=["text"]
        ),
    )
    llm = OpenAIRealtimeLLMService(
        api_key="key", base_url=f"{os.environ['OPENPERSIST_SERVER']}/v1/realtime", settings=settings
    )
    llm.register_function("press", press)
    tool = FunctionSchema("press", "Presses a button.", {"button": {"type": "string"}}, ["button"])
    context = LLMContext(
        [{"role": "user", "content": "Press the export button"}], ToolsSchema(standard_tools=[tool])
    )
    pair = LLMContextAggregatorPair(context)
    task = PipelineTask(
        Pipeline([pair.user(), llm, Listener(), pair.assistant()]),
        params=PipelineParams(audio_in_sample_rate=24_000),
    )

    async def person():
        print("--- typed", flush=True)
        await task.queue_frame(LLMRunFrame())
        await asyncio.wait_for(said.get(), 20)
        await asyncio.sleep(0.5)
        print("--- spoken", flush=True)
        speech = (FILES / "speech24.pcm").read_bytes()
        for i in range(0, len(speech), 4800):
            await task.queue_frame(InputAudioRawFrame(speech[i : i + 4800], 24_000, 1))
            await asyncio.sleep(0.04)
        await asyncio.wait_for(said.get(), 20)
        print("FINISHED", flush=True)
        await task.queue_frame(EndFrame())

    talking = asyncio.create_task(person())
    await PipelineRunner(handle_sigint=False).run(task)
    await talking


asyncio.run(main())
