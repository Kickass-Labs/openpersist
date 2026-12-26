// Opensky's two ways of talking to a model, in front of a screen that opensky.py holds.
//
//     node opensky.js OPENSKY WS_MODULE alone ADDRESS MODEL
//     node opensky.js OPENSKY WS_MODULE openpersist PORT MODEL
//
// One JSON object per line each way: {ask} comes in, {frame} and {act} go out and are answered by {id, ...}.
const path = require("path"), Module = require("module"), readline = require("readline");
const [repo, ws, side, where, model] = process.argv.slice(2);
const WebSocket = require(path.resolve(ws));
const load = Module._load;
Module._load = (name, ...rest) => (name === "ws" ? WebSocket : load(name, ...rest));
const app = (file) => require(path.resolve(repo, "app", file));

const tell = (message) => process.stdout.write(JSON.stringify(message) + "\n");
const open = new Map();
let last = 0;
const ask = (what) =>
  new Promise((done) => {
    open.set(++last, done);
    tell({ id: last, ...what });
  });

// As in its real app: a call ends before a click that needs a newer picture, and the model is told so.
const { upToNextLook } = app("controls/guard.js");
const act = async (steps) => {
  const { steps: now, note } = upToNextLook(steps);
  const { said, error } = await ask({ act: now });
  if (error) throw Error(error);
  return [said, note].filter(Boolean).join(" ");
};
const callbacks = {
  model,
  preferences: "",
  tr: (text, values = {}) => text.replace(/\{(\w+)\}/g, (all, name) => values[name] ?? all),
  status: (text) => tell({ status: text }),
  cancel() {},
  arm() {},
  frame: async () => (await ask({ frame: true })).image,
  zoom: async (box) => (await ask({ zoom: box })).shot,  // only used without a live connection
  // As in Opensky's own window: what is done belongs to the picture that it was decided on.
  bind: () => act,
  act,
  done: (text) => tell({ done: text }),
  error: (text) => tell({ error: text }),
};

let client;
if (side === "alone") {
  const ChatCompletions = app("chat-completions.js");
  // What its settings call a server of your own. That class (app/vercel.js) adds only speech.
  class Own extends ChatCompletions {
    static label = "Custom gateway";
    endpoint = where + "/v1/chat/completions";
  }
  client = new Own("", callbacks);
} else {
  const Live = app("realtime.js");
  // `openpersist connect` has written our address into it. Only the port differs from side to side.
  class Socket extends WebSocket {
    constructor(url, options) {
      super(url.replace(/^(ws:\/\/[^:/]+):\d+/, `$1:${where}`), options);
    }
  }
  client = new Live("none", callbacks, Socket);
}

readline.createInterface({ input: process.stdin }).on("line", (line) => {
  const message = JSON.parse(line);
  if (message.ask) return client.ask(message.ask);
  open.get(message.id)?.(message);
  open.delete(message.id);
});
