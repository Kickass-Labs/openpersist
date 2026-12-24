// OpenAI's own JavaScript package, pointed at this service. Prints what came back, for tests/test_openai.py.
import OpenAI from "openai";
import { OpenAIRealtimeWS } from "openai/realtime/ws";

const [baseURL, apiKey] = process.argv.slice(2);
const client = new OpenAI({ baseURL, apiKey });
const live = new OpenAIRealtimeWS({ model: "test" }, client);
const texts = [];
const calls = [];

live.on("error", (error) => {
  console.error(error);
  process.exit(1);
});
live.on("session.created", () => {
  const press = {
    type: "function",
    name: "press",
    description: "Press a button on the page.",
    parameters: { type: "object", properties: { button: { type: "string" } }, required: ["button"] },
  };
  const session = { type: "realtime", instructions: "Help.", tools: [press], output_modalities: ["text"] };
  live.send({ type: "session.update", session });
  const content = [{ type: "input_text", text: "Export it" }];
  live.send({ type: "conversation.item.create", item: { type: "message", role: "user", content } });
  live.send({ type: "response.create" });
});
live.on("response.output_text.done", (event) => texts.push(event.text));
live.on("response.function_call_arguments.done", (event) => {
  calls.push(JSON.parse(event.arguments));
  const item = { type: "function_call_output", call_id: event.call_id, output: "pressed" };
  live.send({ type: "conversation.item.create", item });
  live.send({ type: "response.create" });
});
live.on("response.done", () => {
  if (texts.at(-1) !== "Done.") return;
  console.log(JSON.stringify({ texts, calls }));
  live.close();
});
