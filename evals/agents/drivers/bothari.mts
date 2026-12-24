// The live client of BOT-HARI-01's Opendive: src/live.ts.
import fs from "node:fs";
import path from "node:path";

const files = process.env.FILES!;
const { OpenAiStyleLiveBackend } = await import(path.resolve(process.argv[2], "src/live.ts"));
const picture = fs.readFileSync(path.join(files, "frame.jpg"));
const speech = fs.readFileSync(path.join(files, "speech24.pcm"));
const lines = { type: "array", items: { type: "string" } };
const act = { name: "act", description: "Run lines", parameters: { type: "object", properties: { lines }, required: ["lines"] } };

const live = new OpenAiStyleLiveBackend("openai", { apiKey: "key", model: "gpt-realtime", prompt: "You are Opendive.", tools: [act] });
let turns = 0;
live.onEvent((event: any) => {
  console.log(event.kind, JSON.stringify(event).slice(0, 220));
  if (event.kind === "tool_call") for (const call of event.calls) live.sendToolResult(call.id, call.name, "ok", picture);
  if (event.kind !== "turn_complete") return;
  if (++turns === 1) return void speak();
  console.log("FINISHED");
  process.exit(0);
});

async function speak() {
  console.log("--- spoken");
  live.sendFrame(picture);
  for (let i = 0; i < speech.length; i += 4800) {
    live.sendAudio(speech.subarray(i, i + 4800));
    await new Promise((done) => setTimeout(done, 40));
  }
}

await live.ready;
console.log("--- typed");
live.sendFrame(picture);
live.sendText("Press the export button");
setTimeout(() => (console.log("TIMEOUT"), process.exit(2)), 30000);
