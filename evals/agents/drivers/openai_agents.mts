// OpenAI's Agents SDK for JavaScript: a RealtimeAgent with one function, over its WebSocket.
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

const files = process.env.FILES!;
const { resolve } = createRequire(path.resolve(process.argv[2], "package.json"));
const load = (name: string) => import(pathToFileURL(resolve(name)).href);
const { RealtimeAgent, RealtimeSession, tool } = await load("@openai/agents-realtime");
const { z } = await load("zod");
const speech = fs.readFileSync(path.join(files, "speech24.pcm"));
const picture = "data:image/jpeg;base64," + fs.readFileSync(path.join(files, "frame.jpg")).toString("base64");

const press = tool({
  name: "press",
  description: "Presses a button on the screen.",
  parameters: z.object({ button: z.string() }),
  execute: async ({ button }: { button: string }) => (console.log("ACT", button), "pressed"),
});
const agent = new RealtimeAgent({ name: "Presser", instructions: "Press what you are asked to.", tools: [press] });
const session = new RealtimeSession(agent, { transport: "websocket", model: "test" });
session.on("error", (error: unknown) => console.log("ERROR", JSON.stringify(error)));

let ends = 0;
session.on("agent_end", (_: unknown, __: unknown, text: string) => {
  console.log("agent_end", text);
  if (++ends === 2) void speak();
  if (ends === 4) {
    console.log("FINISHED");
    process.exit(0);
  }
});

async function speak() {
  console.log("--- spoken");
  for (let i = 0; i < speech.length; i += 4800) {
    session.sendAudio(new Uint8Array(speech.subarray(i, i + 4800)).buffer);
    await new Promise((done) => setTimeout(done, 40));
  }
}

await session.connect({ apiKey: "key", url: `${process.env.OPENPERSIST_SERVER}/v1/realtime?model=test` });
console.log("--- typed");
session.addImage(picture, { triggerResponse: false });
session.sendMessage("Press the export button");
setTimeout(() => (console.log("TIMEOUT"), process.exit(2)), 30000);
