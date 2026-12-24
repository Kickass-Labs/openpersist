/**
 * A live session from a web page: video, sound and text in, and text and calls to your functions out.
 *
 *   import { connect } from "./openpersist.js";
 *   const live = await connect({ model: "gemma-4-12b", key: getKey, instructions: "...", tools: [openDoor] });
 *   live.watch(videoElement);
 *   await live.listen();
 *   console.log(await live.ask("Who is there?"));
 *
 * It connects again by itself when the connection breaks. Nothing you said is lost then, and no function of yours
 * is called twice for the same call. It does the same as client/session.py, and docs/web.md explains the rest.
 */

const KEEP_TRYING = 120_000; // milliseconds to go on connecting again after the connection breaks
const OPEN_TIMEOUT = 10_000;
const FRAME_TIMEOUT = 20_000; // milliseconds for a frame to arrive
const RATE = 24_000;
const UNKNOWN =
  "unknown: the app was restarted, so this may or may not have happened. Check before doing it again";

export class SessionError extends Error {}

/**
 * Opens a session, or picks up an earlier one if you give its id as `session`.
 *
 * `key` is a function that gets a fresh short-lived key from your own server, because each connection needs one.
 * Leave it out for a server without keys. A tool is `{name, description, parameters, run}`, where `parameters` is
 * a JSON Schema and `run` takes the arguments as one object. A `pause` in speech of this many seconds starts an
 * answer; with null, only `answer` does.
 */
export async function connect(options) {
  const live = new LiveSession(options);
  await live._start();
  return live;
}

class LiveSession {
  #options;
  #tools;
  #settings;
  #listeners = new Map();
  #cleanups = new Set();

  #socket = null; // only while the session is ready to be used
  #end = null; // ends the connection there is, or the one being made
  #waiting = []; // those who wait for the connection
  #began = false;
  #failure = null;

  #asks = new Set(); // those who wait in `ask`
  #unsaved = new Map(); // what was said and is not confirmed yet, by id
  #owed = false; // whether an answer is still to come
  #mustGoOn = false; // whether the model still has to be told that our functions are done
  #results = new Map(); // by call id; null while the function runs
  #reported = new Set(); // call ids whose results went out on this connection
  #working = Promise.resolve();
  #queued = 0;
  #source = null;
  #lastShown = "";
  #seen = ""; // the newest frame given to `see`, because the server doesn't save it
  #frames = 0;
  #onItsWay = ""; // the frame that the server has not confirmed yet
  #arrival;

  constructor({ server = "ws://127.0.0.1:8080", model = "", key, instructions, tools = [], session = "", pause = 0.5 }) {
    this.id = session;
    this.model = model;
    this.#options = { server: server.replace(/\/$/, ""), key };
    this.#tools = new Map(tools.map((tool) => [tool.name, tool]));
    this.#settings = {
      type: "realtime",
      tools: tools.map(({ name, description = "", parameters = { type: "object", properties: {} } }) => ({
        type: "function",
        name,
        description,
        parameters,
      })),
      audio: {
        input: {
          format: { type: "audio/pcm", rate: RATE },
          turn_detection: pause === null ? null : { type: "server_vad", silence_duration_ms: Math.round(pause * 1000) },
        },
      },
    };
    if (instructions !== undefined) this.#settings.instructions = instructions;
  }

  // What you use

  /** Calls `listener` with every event of this type, as docs/protocol.md describes them. "*" is all of them. Our own
   * are "disconnected" and "connected" around a break, and "closed", once, with an `error` when it can't go on. */
  on(type, listener) {
    this.#listeners.set(type, [...(this.#listeners.get(type) ?? []), listener]);
    return this;
  }

  /** Says something in writing, with pictures if you like, and asks for an answer unless told not to. */
  async say(text, { pictures = [], answer = true } = {}) {
    await this.#say(await message(text, pictures));
    if (answer) await this.answer();
  }

  /** Asks for an answer now. After `say` and after speech, one comes by itself. */
  async answer() {
    this.#owed = true;
    await this.#send("response.create");
  }

  /** Says something and waits for the model to answer in words, once it has made all its calls. */
  async ask(text, { pictures = [] } = {}) {
    const item = await message(text, pictures);
    return new Promise((resolve, reject) => {
      const ask = { id: item.id, resolve, reject, heard: false };
      this.#asks.add(ask);
      this.#say(item)
        .then(() => this.answer())
        .catch((error) => {
          this.#asks.delete(ask);
          reject(error);
        });
    });
  }

  /** Shows one new frame: a video, canvas or image element, or a data URL. The model looks at the newest one. */
  async see(picture) {
    const image = await draw(picture);
    if (!image) return;
    this.#seen = image;
    await this.#send("input_image_buffer.append", { image });
  }

  /** Keeps showing a video or canvas element, a MediaStream (a camera or a shared screen), or what a function
   * returns, every so many seconds. It always shows a fresh frame after your functions ran. Returns a function that stops it. */
  watch(source, { every = 0.5 } = {}) {
    if (this.#source) throw new SessionError("this session is already watching something");
    if (this.#failure) throw this.#failure;
    if (source instanceof MediaStream) {
      const video = Object.assign(document.createElement("video"), { srcObject: source, muted: true, playsInline: true });
      video.play().catch(() => {});
      source = video;
    }
    this.#source = source;
    let timer;
    const look = async () => {
      if (this.#socket && this.#queued === 0 && !this.#onItsWay) await this.#show();
      if (this.#source === source) timer = setTimeout(look, every * 1000);
    };
    look();
    return this.#keep(() => {
      clearTimeout(timer);
      if (this.#source === source) this.#source = null;
    });
  }

  /** Lets the model hear a MediaStream, or the microphone. Browsers only allow it after the user pressed something.
   * Returns a function that stops it. What is said while the connection is broken is not heard. */
  async listen(stream) {
    if (this.#failure) throw this.#failure;
    const own = !stream;
    stream ??= await navigator.mediaDevices.getUserMedia({ audio: true });
    const context = new AudioContext();
    const stop = this.#keep(() => {
      context.close();
      if (own) stream.getTracks().forEach((track) => track.stop());
    });
    try {
      const module = URL.createObjectURL(new Blob([RECORDER], { type: "text/javascript" }));
      await context.audioWorklet.addModule(module).finally(() => URL.revokeObjectURL(module));
      const recorder = new AudioWorkletNode(context, "recorder", { numberOfOutputs: 0 });
      recorder.port.onmessage = ({ data }) => {
        if (this.#socket) this.#sendNow("input_audio_buffer.append", { audio: btoa(String.fromCharCode(...new Uint8Array(data))) });
      };
      context.createMediaStreamSource(stream).connect(recorder);
      await context.resume();
    } catch (error) {
      stop();
      throw error;
    }
    return stop;
  }

  /** Stops the answer that is being written. */
  async stop() {
    await this.#send("response.cancel");
  }

  /** Gives it a new job partway through. */
  async change(instructions) {
    this.#settings.instructions = instructions;
    await this.#send("session.update", { session: { instructions } });
  }

  /** Leaves the session. `connect` with its id picks it up again. */
  close() {
    this.#fail(new SessionError("the session was closed by this page"));
  }

  // Staying connected

  async _start() {
    const offline = () => this.#end?.({ code: 1006 }); // the browser itself may notice only much later
    addEventListener("offline", offline);
    this.#keep(() => removeEventListener("offline", offline));
    this.#stayConnected().catch((error) => this.#fail(error));
    await this.#ready();
  }

  async #stayConnected() {
    let giveUpAt = 0;
    let wait = 250;
    while (!this.#failure) {
      let error;
      const { code, reason } = await this.#connection().catch((e) => ({ code: 0, reason: String((error = e)?.message ?? e) }));
      const wasReady = this.#socket !== null;
      this.#socket = null;
      if (wasReady && !this.#failure) this.#tell("disconnected", { type: "disconnected" });
      this.#arrived();
      if (this.#failure) return;
      if (error instanceof SessionError) throw error;
      if (wasReady) [giveUpAt, wait] = [Date.now() + KEEP_TRYING, 250];
      if (code >= 4000) throw new SessionError(reason || `the server ended the session (${code})`);
      if (!this.#began || Date.now() >= giveUpAt) {
        // Browsers don't tell a page why a WebSocket was refused.
        throw new SessionError(reason || `no connection to ${this.#options.server}. Check the address, the model's name, the key, and whether this page may connect`);
      }
      await new Promise((resolve) => setTimeout(resolve, wait * (0.5 + Math.random() / 2)));
      wait = Math.min(2 * wait, 2000);
    }
  }

  /** One connection, from beginning to end. Returns why it ended. */
  async #connection() {
    const { server, key } = this.#options;
    const secret = typeof key === "function" ? await key() : key;
    if (this.#failure) return {};
    const query = new URLSearchParams({ ...(this.model && { model: this.model }), ...(this.id && { session: this.id }) });
    // A page can't set headers here, so the key goes along as a protocol, as in OpenAI's API.
    const socket = new WebSocket(`${server}/v1/realtime?${query}`, ["realtime", ...(secret ? [`openai-insecure-api-key.${secret}`] : [])]);
    let calls;
    let timeout;
    try {
      return await new Promise((resolve, reject) => {
        this.#end = resolve;
        timeout = setTimeout(() => resolve({ code: 1006 }), OPEN_TIMEOUT);
        socket.onclose = resolve;
        socket.onmessage = ({ data }) => {
          const event = JSON.parse(data);
          try {
            if (this.#socket) return this.#take(event);
            if (event.type === "session.created") {
              this.id = event.session.id;
              this.model = event.session.model;
              calls = event.session.unconfirmed_calls;
              socket.send(JSON.stringify({ type: "session.update", session: this.#settings }));
            } else if (event.type === "error") {
              reject(new SessionError(event.error.message));
            } else if (event.type === "session.updated") {
              clearTimeout(timeout);
              this.#socket = socket;
              this.#catchUp(calls);
              this.#began = true;
              this.#waiting.splice(0).forEach(({ resolve }) => resolve());
              this.#tell("connected", { type: "connected" });
            }
          } catch (error) {
            reject(error);
          }
        };
      });
    } finally {
      clearTimeout(timeout);
      this.#end = socket.onclose = socket.onmessage = null;
      socket.close();
    }
  }

  /** Tells the server what it missed, and asks again for an answer that never came. */
  #catchUp(calls) {
    this.#lastShown = "";
    this.#reported.clear();
    if (this.#seen && !this.#source) this.#sendNow("input_image_buffer.append", { image: this.#seen });
    for (const item of this.#unsaved.values()) this.#sendNow("conversation.item.create", { item });
    const neverSeen = calls.filter((call) => !this.#results.has(call.call_id));
    for (const { call_id: id } of calls) {
      if (!this.#began && !this.#results.has(id)) this.#results.set(id, UNKNOWN); // given to a page that is gone
      this.#report(id);
    }
    if (this.#began && neverSeen.length) {
      this.#queue(neverSeen); // they never got here, so they can still be carried out
    } else if (this.#owed || calls.length) {
      this.#owed = this.#mustGoOn = true;
      if (calls.every((call) => this.#results.get(call.call_id) != null)) this.#goOn();
    }
  }

  async #ready() {
    if (this.#failure) throw this.#failure;
    if (!this.#socket) await new Promise((resolve, reject) => this.#waiting.push({ resolve, reject }));
  }

  /** Waits while the connection is being made again. */
  async #send(type, fields) {
    if (!this.#socket && this.#began && ["conversation.item.create", "response.create"].includes(type)) {
      if (this.#failure) throw this.#failure;
      return; // `#catchUp` sees to it
    }
    await this.#ready();
    this.#sendNow(type, fields);
  }

  #sendNow(type, fields) {
    if (this.#socket?.readyState === WebSocket.OPEN) this.#socket.send(JSON.stringify({ type, ...fields }));
  }

  async #say(item) {
    this.#unsaved.set(item.id, item); // sent again after a lost connection, until the server confirms it
    await this.#send("conversation.item.create", { item });
  }

  #fail(error) {
    if (this.#failure) return;
    this.#failure = error;
    this.#arrived();
    this.#end?.({ code: 1000 });
    this.#socket = null;
    for (const cleanup of [...this.#cleanups]) cleanup();
    for (const { reject } of [...this.#waiting.splice(0), ...this.#asks]) reject(error);
    this.#asks.clear();
    this.#tell("closed", { type: "closed", error });
  }

  /** Remembers how to stop something, for when the session ends. */
  #keep(cleanup) {
    const stop = () => {
      if (this.#cleanups.delete(stop)) cleanup();
    };
    this.#cleanups.add(stop);
    return stop;
  }

  // What comes in

  #take(event) {
    if (event.type === "conversation.item.done") this.#unsaved.delete(event.item.id);
    if (event.type === "response.created") for (const ask of this.#asks) ask.heard = !this.#unsaved.has(ask.id);
    if (event.type === "input_audio_buffer.committed") this.#owed = true;
    if (event.type === "input_image_buffer.appended" && event.client_event_id === this.#onItsWay) this.#arrived();
    if (event.type === "response.done") this.#answered(event.response);
    this.#tell(event.type, event);
  }

  /** Frames go one at a time. On a slow line they would otherwise queue up, with everything else behind them. */
  #arrived() {
    clearTimeout(this.#arrival);
    this.#onItsWay = "";
  }

  #tell(type, event) {
    for (const listener of [...(this.#listeners.get(type) ?? []), ...(this.#listeners.get("*") ?? [])]) {
      try {
        listener(event);
      } catch (error) {
        console.error(error); // a mistake in the page must not end the session
      }
    }
  }

  #answered({ output, status, status_details: details }) {
    const calls = output.filter((item) => item.type === "function_call");
    if (calls.length) return this.#queue(calls);
    if (details?.reason === "turn_detected") return; // someone spoke, and gets an answer once they stop
    const text = output.flatMap((item) => item.content.map((part) => part.text)).join("");
    // It keeps watching, and an answer is still to come. With nothing to watch, that was all.
    if (!text && status === "completed" && (this.#seen || this.#source)) return;
    this.#owed = false;
    for (const ask of this.#asks) {
      if (!ask.heard) continue;
      this.#asks.delete(ask);
      if (status === "failed") ask.reject(new SessionError(details.error.message));
      else ask.resolve(text);
    }
  }

  // Your functions, one after another

  #queue(calls) {
    this.#owed = this.#mustGoOn = true;
    for (const call of calls.filter((call) => !this.#results.has(call.call_id))) {
      this.#results.set(call.call_id, null);
      this.#queued++;
      this.#working = this.#working.then(async () => {
        this.#results.set(call.call_id, this.#failure ? UNKNOWN : await this.#run(call));
        this.#report(call.call_id);
        if (--this.#queued === 0) await this.#goOn();
      });
    }
  }

  /** What the model is told. A failure is told too, so that it can try something else. */
  async #run({ name, arguments: values }) {
    try {
      const tool = this.#tools.get(name);
      if (!tool) return "failed: there is no such function";
      const result = await tool.run(JSON.parse(values));
      return typeof result === "string" ? result : (JSON.stringify(result) ?? "ok");
    } catch (error) {
      console.error(error);
      return `failed: ${String(error).slice(0, 500)}`;
    }
  }

  #report(id) {
    if (!this.#socket || this.#reported.has(id) || this.#results.get(id) == null) return;
    this.#reported.add(id);
    this.#sendNow("conversation.item.create", {
      item: { type: "function_call_output", call_id: id, output: this.#results.get(id) },
    });
  }

  async #goOn() {
    if (!this.#mustGoOn || !this.#socket) return; // without a connection, `#catchUp` does it
    this.#mustGoOn = false;
    const socket = this.#socket;
    await this.#show();
    if (this.#socket === socket) this.#sendNow("response.create");
  }

  async #show() {
    if (!this.#source) return;
    try {
      const image = await draw(typeof this.#source === "function" ? await this.#source() : this.#source);
      if (!image || image === this.#lastShown || !this.#socket) return;
      this.#lastShown = image;
      this.#onItsWay = `frame_${++this.#frames}`;
      clearTimeout(this.#arrival);
      // The browser may take minutes to notice that a connection is dead.
      this.#arrival = setTimeout(() => this.#end?.({ code: 1006 }), FRAME_TIMEOUT);
      this.#sendNow("input_image_buffer.append", { image, event_id: this.#onItsWay });
    } catch (error) {
      console.warn("no picture this time:", error);
    }
  }
}

/** A JPEG as a data URL, at most 1280 pixels wide or high, or null if there is nothing to see yet. */
async function draw(picture) {
  if (!picture || typeof picture === "string") return picture;
  if (picture instanceof HTMLVideoElement && picture.readyState < 2) return null;
  const width = picture.videoWidth || picture.naturalWidth || picture.width;
  const height = picture.videoHeight || picture.naturalHeight || picture.height;
  if (!width || !height) return null;
  const scale = Math.min(1, 1280 / Math.max(width, height));
  const canvas = document.createElement("canvas");
  [canvas.width, canvas.height] = [Math.round(width * scale), Math.round(height * scale)];
  canvas.getContext("2d").drawImage(picture, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.8);
}

async function message(text, pictures) {
  const images = (await Promise.all(pictures.map(draw))).filter(Boolean);
  const content = [{ type: "input_text", text }, ...images.map((image_url) => ({ type: "input_image", image_url }))];
  const id = `item_${Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("")}`;
  return { id, type: "message", role: "user", content };
}

/** Runs beside the page: turns what the microphone gives into 16-bit samples at 24 kHz, 0.1 s at a time. */
const RECORDER = `
registerProcessor("recorder", class extends AudioWorkletProcessor {
  chunk = new Int16Array(${RATE / 10}); filled = 0; place = 0; sum = 0; count = 0;
  process([[samples]]) {
    for (const sample of samples ?? []) {
      this.sum += sample; this.count++;
      for (this.place += ${RATE}; this.place >= sampleRate; this.place -= sampleRate) {
        if (this.count) { this.value = this.sum / this.count; this.sum = this.count = 0; }
        this.chunk[this.filled++] = Math.max(-1, Math.min(1, this.value)) * 32767;
        if (this.filled === this.chunk.length) { this.port.postMessage(this.chunk.slice().buffer); this.filled = 0; }
      }
    }
    return true;
  }
});`;
