// The live client of Valen-Team's Open Skydive: desktop/openai-realtime.mjs. It takes speech only.
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const files = process.env.FILES;
const WebSocket = createRequire(path.join(files, "/"))("ws");
const { OpenAiRealtimeSession } = await import(path.resolve(process.argv[2], "desktop/openai-realtime.mjs"));
const picture = "data:image/jpeg;base64," + fs.readFileSync(path.join(files, "frame.jpg")).toString("base64");
const pcm = fs.readFileSync(path.join(files, "speech24.pcm"));
const speech = Float32Array.from({ length: pcm.length / 2 }, (_, i) => pcm.readInt16LE(i * 2) / 32768);
const say = (what, more = "") => console.log(what, JSON.stringify(more).slice(0, 220));

let turns = 0;
const live = new OpenAiRealtimeSession(
  {
    apiKey: "sk-proj-" + "0".repeat(32), // only its shape is checked
    endpoint: `${process.env.ADDRESS}/realtime?model=test`,
    Socket: WebSocket,
    // The model has to name the picture it acts on.
    tagFrame: (image, id) => (fs.writeFileSync(path.join(files, "frame-id"), id), { image, scaleY: 1 }),
  },
  {
    onReady: () => say("READY"),
    onError: (error) => say("ERROR", error),
    onClose: (reason) => say("CLOSED", reason),
    onText: (text) => say("TEXT", text.text),
    onTranscript: (text) => say("HEARD", text),
    onProposeActions: async (event) => (say("ACT", event.actions), { status: "executed", executed: true, executedActions: event.actions }),
    onFreshFrame: () => live.sendFrame(picture, { force: true }),
    onTurnComplete: () => say("TURN", ++turns),
  },
);
await live.connect();
live.setScreenSharing(true);
live.setMicActive(true);
for (let round = 0; round < 2; round++) {
  say("--- spoken");
  live.sendFrame(picture, { force: true });
  for (let i = 0; i < speech.length; i += 2400) {
    live.pushAudio(speech.subarray(i, i + 2400), 24000);
    if (i % 24000 === 0) live.sendFrame(picture);
    await new Promise((done) => setTimeout(done, 60));
  }
  await new Promise((done) => setTimeout(done, 2000));
}
say("FINISHED");
process.exit(0);
