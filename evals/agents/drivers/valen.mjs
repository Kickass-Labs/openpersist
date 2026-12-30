// The planner of Valen-Team's Open Skydive for a model with an address: the connection test of its setup window, a typed
// request whose actions come out while they are written, the look after it, a stopped request, and a question after it.
import path from "node:path";
import fs from "node:fs";
import { pathToFileURL } from "node:url";

const desk = (file) => import(pathToFileURL(path.resolve(process.argv[2], "desktop", file)).href);
const { probeConnection } = await desk("probe.mjs");
const { loadConfig, selectModel } = await desk("config.mjs");
const { nativePlanner } = await desk("native-route.mjs");
const { createModelConnectionPool } = await desk("instant-warmup.mjs");
const say = (what, more = "") => console.log(what, JSON.stringify(more).slice(0, 220));

const address = `${process.env.OPENPERSIST_SERVER.replace("ws", "http")}/v1`;
const form = { provider: "proxy", protocol: "chat", baseUrl: address, token: "none", model: "test" };
say("TEST", await probeConnection(form));

const settings = { CHAT_BASE_URL: address, CHAT_API_KEY: "none", CHAT_MODEL: "test" };
const provider = selectModel(loadConfig(path.join(process.env.FILES, "no.env"), settings), "chat");
const planner = nativePlanner("chat", provider, () => ({ width: 1280, height: 720 }), createModelConnectionPool().send);
const picture = "data:image/jpeg;base64," + fs.readFileSync(path.join(process.env.FILES, "frame.jpg")).toString("base64");
const ask = (goal, history = [], signal = new AbortController().signal, act = (action) => say("ACT", action)) =>
  planner(
    { goal, config: { desktop: true, speed: "fast", incremental: true }, history, memory: [], rounds: 1, onStreamAction: act },
    picture,
    signal,
  );

const first = await ask("Export the file");
say("PLAN", first);
say("PLAN", await ask("Export the file", first));
const stop = new AbortController();
setTimeout(() => stop.abort(), 700);
say("STOPPED", await ask("Write a long text", [], stop.signal).catch((error) => error.name));
say("PLAN", await ask("Thanks"));
say("FINISHED");
process.exit(0);
