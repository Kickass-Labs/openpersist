// The live client of Opensky and of the agents that grew out of it, which share it: app/realtime.js.
const fs = require("fs"), path = require("path"), Module = require("module");
const repo = path.resolve(process.argv[2]), files = process.env.FILES;
const WebSocket = require(path.join(files, "node_modules/ws"));
const load = Module._load;
Module._load = (name, ...rest) => (name === "ws" ? WebSocket : load(name, ...rest));
const Live = require(path.join(repo, process.argv[3] ?? "app", "realtime.js"));

const picture = "data:image/jpeg;base64," + fs.readFileSync(path.join(files, "frame.jpg")).toString("base64");
const speech = fs.readFileSync(path.join(files, "speech24.pcm"));
const say = (what, more = "") => console.log(what, JSON.stringify(more));
const wait = (ms) => new Promise((done) => setTimeout(done, ms));

const live = new Live("key", {
  model: "gpt-realtime", // the one in the address counts
  preferences: "",
  tr: (text) => text,
  status() {},
  cancel() {},
  frame: async () => picture,
  act: async (steps) => (say("ACT", steps), "Executed"),
  done: (text) => (say("DONE", text), next()),
  error: (text) => (say("ERROR", text), process.exit(1)),
}, WebSocket);

const steps = [
  () => (say("--- typed"), live.ask("Press the export button")),
  async () => {
    say("--- spoken");
    for (let i = 0; i < speech.length; i += 4800) {
      live.audio(speech.subarray(i, i + 4800));
      await wait(40);
    }
  },
  async () => {
    say("--- a second request during the first");
    live.ask("One");
    await wait(30);
    live.ask("Two");
  },
  async () => {
    say("--- stopped just after the answer ended");
    live.pending = true;
    live.interrupt();
    await wait(500);
    say("FINISHED");
    process.exit(0);
  },
];
const next = () => setTimeout(() => steps.shift()?.(), 200);
next();
setTimeout(() => (say("TIMEOUT"), process.exit(2)), 30000);
