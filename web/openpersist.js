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
const AGAIN_TIMEOUT = 5_000; // once it has worked, because a request sent while the network was away may never arrive
const FRAME_TIMEOUT = 20_000; // milliseconds for a frame to arrive
const RATE = 24_000;
const TO_CALL = 6_000; // milliseconds for a WebRTC connection to come about, before a WebSocket is used instead
const TAIL = 200; // milliseconds
const SURE = 8; // milliseconds that the time of a frame may be wrong
const TRIES = 3; // how often WebRTC may fail in a row once it has worked
const LISTEN = 500; // milliseconds between looks at whether a WebRTC connection is still alive. The server shows it every second
const LOST = 7; // looks in a row without a sign of life after which it is made again
const MOST = 180_000; // letters of pictures in one event over WebRTC, which takes 256 KB at once
const MOST_TEXT = 20_000; // letters of a result that a server takes
const CALLED_OFF = "not carried out: the app stopped this answer";
const UNKNOWN =
  "unknown: the app was restarted, so this may or may not have happened. Check before doing it again";

export class SessionError extends Error {}

/**
 * Opens a session, or picks up an earlier one if you give its id as `session`.
 *
 * `key` is a function that gets a fresh short-lived key from your own server, because each connection needs one.
 * Leave it out for a server without keys. A tool is `{name, description, parameters, run}`, where `parameters` is
 * a JSON Schema and `run` takes the arguments as one object. One with `once: true` reports something that the model
 * sees, and is called once each time that becomes true. One with `background: true` may take long: the session goes on
 * meanwhile, and the model tells the user when it is done. With `transport: "webrtc"`, video and sound take less of
 * the line and cope with a bad one; where that can't connect, it goes on over a WebSocket by itself. A `pause` in
 * speech of this many seconds starts an answer; with null, only `answer` does. With `early`, the model can also call
 * your functions while someone is still speaking: it is asked again after this many seconds of new speech, such as 0.3.
 * `language`, such as "de", helps to write speech down; without it, the server finds out which one is spoken.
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

  #line = null; // the connection, over WebRTC or a WebSocket; only while the session is ready to be used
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
  #moreToCome = false; // whether the answer that these are from has not ended yet
  #calledOff = new Set(); // calls that `stop` came before
  #source = null;
  #lastShown = "";
  #shownAt = 0;
  #connectedAt = 0;
  #seen = ""; // the newest frame given to `see`, because the server doesn't save it
  #frames = 0;
  #failedCalls = 0; // in a row, over WebRTC
  #calledOnce = false;
  #film = null; // what is watched, as a video track for WebRTC
  #microphone = null;
  #heard = false; // whether sound went out over the WebSocket since the last `answer`
  #onItsWay = ""; // the frame that the server has not confirmed yet
  #arrival;

  constructor({
    server = "ws://127.0.0.1:8080",
    model = "",
    key,
    instructions,
    tools = [],
    session = "",
    pause = 0.5,
    early = null,
    language = "",
    transport = "websocket",
  }) {
    if (!["websocket", "webrtc"].includes(transport)) throw new SessionError('transport must be "websocket" or "webrtc"');
    if (early !== null && pause === null) throw new SessionError("early needs a pause, because something has to end what is said");
    const turns = pause === null ? null : { type: "server_vad", silence_duration_ms: Math.round(pause * 1000) };
    if (early !== null) turns.early_response_ms = Math.round(early * 1000);
    this.transport = transport; // the one in use: "webrtc" becomes "websocket" where it can't connect
    this.id = session;
    this.model = model;
    this.#options = { server: server.replace(/\/$/, ""), key, pause };
    this.#tools = new Map(tools.map((tool) => [tool.name, tool]));
    this.#settings = {
      type: "realtime",
      tools: tools.map(({ name, description = "", parameters = { type: "object", properties: {} }, once, background }) => ({
        type: "function",
        name,
        description,
        parameters,
        ...(once && { once }),
        ...(background && { background }),
      })),
      audio: {
        input: {
          format: { type: "audio/pcm", rate: RATE },
          turn_detection: turns,
        },
      },
    };
    if (language) this.#settings.audio.input.transcription = { language };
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
    await this.#say(await message(text, pictures, this.#most));
    if (answer) await this.answer();
  }

  /** Asks for an answer now. After `say` and after speech, one comes by itself. */
  async answer() {
    this.#owed = true;
    const calling = this.transport === "webrtc";
    if (this.#options.pause === null && (calling ? this.#microphone : this.#heard)) {
      // Nothing else says that this was all. Over WebRTC, sound travels separately, and the last of it is on its way.
      if (calling) await new Promise((resolve) => setTimeout(resolve, TAIL));
      this.#heard = false;
      await this.#send("input_audio_buffer.commit");
    }
    // The first picture may still be on its way too, and the model should see something from its first answer on.
    if (this.#source && !this.#lastShown && !this.#line?.filmed) await this.#show();
    await this.#send("response.create");
  }

  /** Says something and waits for the model to answer in words, once it has made all its calls. */
  async ask(text, { pictures = [] } = {}) {
    const item = await message(text, pictures, this.#most);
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
    const image = await draw(picture, this.#most);
    if (!image) return;
    this.#seen = image;
    await this.#send("input_image_buffer.append", { image });
  }

  /** Keeps showing a video or canvas element, a MediaStream (a camera or a shared screen), or what a function
   * returns, every so many seconds, or less often on a slow line: 0.5 for pictures and 0.1 for video over WebRTC. It
   * always shows a fresh frame after your functions ran. Returns a function that stops it. */
  watch(source, { every } = {}) {
    if (this.#source) throw new SessionError("this session is already watching something");
    if (this.#failure) throw this.#failure;
    if (globalThis.MediaStream && source instanceof MediaStream) {
      const video = Object.assign(document.createElement("video"), { srcObject: source, muted: true, playsInline: true });
      video.play().catch(() => {});
      source = video;
    }
    this.#source = source;
    let timer;
    const look = async () => {
      const filming = this.transport === "webrtc";
      const wait = (every ?? (filming ? 0.1 : 0.5)) * 1000;
      const next = performance.now() + wait;
      if (filming) await this.#shoot();
      let pause = 10; // until the frame before has arrived
      if (!this.#onItsWay || filming) {
        // At first, pictures would only be in the way of the video.
        const due = !filming || Date.now() - Math.max(this.#shownAt, this.#connectedAt + 500) >= 500;
        if (this.#line && this.#queued === 0 && !this.#onItsWay && !this.#line.filmed && due) await this.#show();
        pause = Math.max(0, next - performance.now());
      }
      if (this.#source === source) timer = setTimeout(look, pause);
    };
    look();
    return this.#keep(() => {
      clearTimeout(timer);
      if (this.#source !== source) return;
      this.#source = null;
      this.#film?.track.stop();
      this.#film = null;
      this.#line?.show?.(null);
    });
  }

  /** Lets the model hear a MediaStream, or the microphone. Browsers only allow it after the user pressed something.
   * Returns a function that stops it. What is said while the connection is broken is not heard. */
  async listen(stream) {
    if (this.#failure) throw this.#failure;
    const own = !stream;
    stream ??= await navigator.mediaDevices.getUserMedia({ audio: true });
    const context = new AudioContext();
    const [track] = stream.getAudioTracks();
    const stop = this.#keep(() => {
      if (this.#microphone === track) {
        this.#microphone = null;
        this.#line?.hear?.(null);
      }
      context.close();
      if (own) stream.getTracks().forEach((track) => track.stop());
    });
    try {
      const module = URL.createObjectURL(new Blob([RECORDER], { type: "text/javascript" }));
      await context.audioWorklet.addModule(module).finally(() => URL.revokeObjectURL(module));
      const recorder = new AudioWorkletNode(context, "recorder", { numberOfOutputs: 0 });
      recorder.port.onmessage = ({ data }) => {
        if (!this.#line || this.#line.hear) return;
        this.#heard = true;
        this.#sendNow("input_audio_buffer.append", { audio: btoa(String.fromCharCode(...new Uint8Array(data))) });
      };
      context.createMediaStreamSource(stream).connect(recorder);
      await context.resume();
      this.#microphone = track; // which WebRTC takes as it is
      this.#line?.hear?.(track);
    } catch (error) {
      stop();
      throw error;
    }
    return stop;
  }

  /** Stops the answer that is being written, and what it called that hasn't begun yet. */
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
      const wasReady = this.#line !== null;
      this.#line = null;
      if (wasReady && !this.#failure) this.#tell("disconnected", { type: "disconnected" });
      this.#arrived();
      if (this.#failure) return;
      // Once it has worked, a server that can't be reached is just away.
      if ((error instanceof NoCall || (error instanceof Away && !this.#calledOnce)) && this.#giveUpCalling()) continue;
      if (error instanceof SessionError) throw error;
      if (wasReady) [giveUpAt, wait] = [Date.now() + KEEP_TRYING, 250];
      if (code >= 4000) throw new SessionError(reason || `the server ended the session (${code})`);
      if (!this.#began || Date.now() >= giveUpAt) {
        if (error instanceof Refused) throw new SessionError(reason);
        // Browsers don't tell a page why a WebSocket was refused.
        throw new SessionError(reason || `no connection to ${this.#options.server}. Check the address, the model's name, the key, and whether this page may connect`);
      }
      await new Promise((resolve) => setTimeout(resolve, wait * (0.5 + Math.random() / 2)));
      wait = Math.min(2 * wait, 2000);
    }
  }

  /** Whether to go on over a WebSocket. Some networks let nothing else through. */
  #giveUpCalling() {
    if (++this.#failedCalls < (this.#calledOnce ? TRIES : 1)) return false;
    this.transport = "websocket";
    this.#film?.track.stop();
    this.#film = null;
    console.warn("WebRTC can't connect here, so this session uses a WebSocket");
    return true;
  }

  /** One connection, from beginning to end. Returns why it ended. */
  async #connection() {
    const { server, key } = this.#options;
    const secret = typeof key === "function" ? await key() : key;
    if (this.#failure) return {};
    const query = new URLSearchParams({ ...(this.model && { model: this.model }), ...(this.id && { session: this.id }) });
    let line;
    let calls;
    let running;
    let timeout;
    try {
      return await new Promise((resolve, reject) => {
        this.#end = resolve;
        timeout = setTimeout(() => resolve({ code: 1006 }), this.#began ? AGAIN_TIMEOUT : OPEN_TIMEOUT);
        const take = (data) => {
          const event = JSON.parse(data);
          try {
            if (this.#line) return this.#take(event);
            if (event.type === "session.created") {
              this.id = event.session.id;
              this.model = event.session.model;
              calls = event.session.unconfirmed_calls;
              running = event.session.running_calls ?? [];
              line.send(JSON.stringify({ type: "session.update", session: this.#settings }));
            } else if (event.type === "error") {
              reject(new SessionError(event.error.message));
            } else if (event.type === "session.updated") {
              clearTimeout(timeout);
              this.#line = line;
              this.#connectedAt = Date.now();
              if (line.show) [this.#calledOnce, this.#failedCalls] = [true, 0];
              line.show?.(this.#film?.track);
              line.hear?.(this.#microphone);
              this.#catchUp(calls);
              this.#catchUpAside(running);
              this.#began = true;
              this.#waiting.splice(0).forEach(({ resolve }) => resolve());
              this.#tell("connected", { type: "connected" });
            }
          } catch (error) {
            reject(error);
          }
        };
        line = (this.transport === "webrtc" ? call : dial)(server, query, secret, take, resolve, reject);
      });
    } finally {
      clearTimeout(timeout);
      this.#end = null;
      line?.close();
    }
  }

  /** Tells the server what it missed, and asks again for an answer that never came. */
  #catchUp(calls) {
    this.#moreToCome = false;
    this.#lastShown = "";
    this.#reported.clear();
    if (this.#seen && !this.#source) this.#sendNow("input_image_buffer.append", { image: this.#seen });
    for (const item of this.#unsaved.values()) this.#sendNow("conversation.item.create", { item, event_id: item.id });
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

  /** The same for what runs in the background, which no answer waits for. */
  #catchUpAside(calls) {
    for (const call of calls) {
      const known = this.#results.has(call.call_id); // it may still be running here
      if (!known && this.#began) this.#runAside(call); // it never got here
      else if (!known) this.#results.set(call.call_id, UNKNOWN); // given to a page that is gone
      this.#report(call.call_id);
    }
  }

  async #ready() {
    if (this.#failure) throw this.#failure;
    if (!this.#line) await new Promise((resolve, reject) => this.#waiting.push({ resolve, reject }));
  }

  /** Waits while the connection is being made again. */
  async #send(type, fields) {
    if (!this.#line && this.#began && ["conversation.item.create", "response.create"].includes(type)) {
      if (this.#failure) throw this.#failure;
      return; // `#catchUp` sees to it
    }
    await this.#ready();
    this.#sendNow(type, fields);
  }

  #sendNow(type, fields) {
    this.#line?.send(JSON.stringify({ type, ...fields }));
  }

  async #say(item) {
    this.#unsaved.set(item.id, item); // sent again after a lost connection, until the server confirms it
    await this.#send("conversation.item.create", { item, event_id: item.id });
  }

  #fail(error) {
    if (this.#failure) return;
    this.#failure = error;
    this.#arrived();
    this.#end?.({ code: 1000 });
    this.#line = null;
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
    if (event.type === "response.function_call_arguments.done") {
      this.#moreToCome = true; // the next one may still be on its way
      this.#queue([event]);
    }
    if (event.type === "response.done") {
      this.#moreToCome = false;
      this.#answered(event.response);
    }
    if (event.type === "error") this.#refused(event.error);
    this.#tell(event.type, event);
  }

  /** Something that was said, such as a text that is too long. No answer to it will come. */
  #refused({ event_id: id, message }) {
    this.#unsaved.delete(id);
    for (const ask of this.#asks) {
      if (ask.id !== id) continue;
      this.#asks.delete(ask);
      ask.reject(new SessionError(message));
    }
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
    const stopped = details?.reason === "client_cancelled";
    if (calls.length && !stopped) return this.#queue(calls);
    if (calls.length) {
      for (const call of calls) this.#calledOff.add(call.call_id);
      this.#mustGoOn = false;
    }
    if (details?.reason === "turn_detected") return; // someone spoke, and gets an answer once they stop
    const text = output.flatMap((item) => (item.content ?? []).map((part) => part.text)).join("");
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

  // Your functions: one after another, and those in the background beside them

  #queue(calls) {
    this.#owed = this.#mustGoOn = true;
    for (const call of calls.filter((call) => !this.#results.has(call.call_id))) {
      if (this.#tools.get(call.name)?.background) {
        this.#runAside(call);
        continue;
      }
      this.#results.set(call.call_id, null);
      this.#queued++;
      this.#working = this.#working.then(async () => {
        this.#results.set(call.call_id, this.#failure ? UNKNOWN : await this.#run(call));
        this.#report(call.call_id);
        this.#queued--;
      });
    }
    this.#working = this.#working.then(() => {
      if (this.#queued === 0 && !this.#moreToCome) return this.#goOn();
    });
  }

  /** Nothing waits for it, and the server sees to it that the model tells the result. */
  async #runAside(call) {
    this.#results.set(call.call_id, null);
    this.#results.set(call.call_id, await this.#run(call));
    this.#report(call.call_id);
  }

  /** What the model is told. A failure is told too, so that it can try something else. */
  async #run({ call_id: id, name, arguments: values }) {
    if (this.#calledOff.has(id)) return CALLED_OFF;
    try {
      const tool = this.#tools.get(name);
      if (!tool) return "failed: there is no such function";
      const result = await tool.run(JSON.parse(values));
      const text = typeof result === "string" ? result : (JSON.stringify(result) ?? "ok");
      if (text.length <= MOST_TEXT) return text;
      console.warn(`${name} returned ${text.length} characters; the model only gets the beginning`);
      const note = `\n[cut off here: this is the beginning of ${text.length} characters]`;
      return text.slice(0, MOST_TEXT - note.length).replace(/[\uD800-\uDBFF]$/, "") + note; // no half of an emoji
    } catch (error) {
      console.error(error);
      return `failed: ${String(error).slice(0, 500)}`;
    }
  }

  #report(id) {
    if (!this.#line || this.#reported.has(id) || this.#results.get(id) == null) return;
    this.#reported.add(id);
    this.#sendNow("conversation.item.create", {
      item: { type: "function_call_output", call_id: id, output: this.#results.get(id) },
    });
  }

  async #goOn() {
    if (!this.#mustGoOn || !this.#line) return; // without a connection, `#catchUp` does it
    this.#mustGoOn = false;
    const line = this.#line;
    // Once there is video, the server waits for a frame that shows what the functions did, and learns here which do.
    let more = { frame_after: null }; // the picture goes ahead of the question, or there is no new one
    if (line.filmed) {
      await this.#shoot();
      more = { frame_after: { ms: Date.now() + SURE } };
      await new Promise((resolve) => setTimeout(resolve, SURE + 1));
      await this.#shoot(); // which is certainly new enough, and need not wait for the next one of `watch`
    } else await this.#show();
    if (this.#line === line) this.#sendNow("response.create", more);
  }

  get #most() {
    return this.transport === "webrtc" ? MOST : Infinity;
  }

  /** The next frame of the video for WebRTC. */
  async #shoot() {
    try {
      const picture = await paint(typeof this.#source === "function" ? await this.#source() : this.#source, this.#film?.canvas);
      if (!picture || !this.#source) return;
      if (!this.#film) {
        const [track] = picture.captureStream(0).getVideoTracks();
        track.contentHint = "detail"; // words must stay readable, even if there are fewer frames then
        this.#film = { canvas: picture, track };
        this.#line?.show?.(track);
      }
      this.#film.track.requestFrame();
    } catch (error) {
      console.warn("no picture this time:", error);
    }
  }

  async #show() {
    if (!this.#source) return;
    try {
      const image = await draw(typeof this.#source === "function" ? await this.#source() : this.#source, this.#most);
      if (!image || image === this.#lastShown || !this.#line) return;
      this.#lastShown = image;
      this.#shownAt = Date.now();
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

/** WebRTC could not connect, though a WebSocket still may. */
class NoCall extends Error {}

/** Nothing answers at the server's address. */
class Away extends Error {}

/** The server said why not. */
class Refused extends Error {}

/** A WebSocket. `take` gets what comes in, and `end` a code and a reason. */
function dial(server, query, key, take, end) {
  // A page can't set headers here, so the key goes along as a protocol, as in OpenAI's API.
  const socket = new WebSocket(`${server}/v1/realtime?${query}`, ["realtime", ...(key ? [`openai-insecure-api-key.${key}`] : [])]);
  socket.onclose = end;
  socket.onmessage = ({ data }) => take(data);
  return {
    send: (text) => socket.readyState === WebSocket.OPEN && socket.send(text),
    close() {
      socket.onclose = socket.onmessage = null;
      socket.close();
    },
  };
}

/** The same over WebRTC, in the way of OpenAI's API. `show` and `hear` take a track, or null for none. */
function call(server, query, key, take, end, fail) {
  if (!globalThis.RTCPeerConnection) throw new NoCall("this browser has no WebRTC");
  const peer = new RTCPeerConnection();
  const channel = peer.createDataChannel("oai-events", { protocol: "openpersist" });
  // Both are there from the start, so that nothing needs to be agreed again once there is something to send.
  const [sound, video] = ["audio", "video"].map((kind) => peer.addTransceiver(kind, { direction: "sendonly" }).sender);
  let timeout;
  let looking;
  let silent = 0;
  let open = true;
  const lost = () => (channel.readyState === "connecting" ? fail(new NoCall("WebRTC could not connect")) : end({ code: 1006 }));
  channel.onclose = lost;
  channel.onopen = () => clearTimeout(timeout);
  channel.onmessage = ({ data }) => {
    const { type, code, reason } = JSON.parse(data);
    silent = 0;
    // Counted in looks and not in time, so that a page that was busy for a while doesn't take that for silence.
    if (type === "session.alive") return (looking ??= setInterval(() => ++silent >= LOST && lost(), LISTEN));
    if (type === "session.closed") return end({ code, reason });
    if (type === "input_image_buffer.video_started") line.filmed = true; // until then, pictures are sent
    take(data);
  };
  peer.onconnectionstatechange = () => {
    clearTimeout(timeout);
    if (["failed", "closed"].includes(peer.connectionState)) lost();
    else if (channel.readyState === "connecting") timeout = setTimeout(lost, TO_CALL);
  };
  const connect = async () => {
    await peer.setLocalDescription();
    const headers = { "Content-Type": "application/sdp", ...(key && { Authorization: `Bearer ${key}` }) };
    const address = `${server.replace(/^ws/, "http")}/v1/realtime/calls?${query}`;
    const answer = await fetch(address, { method: "POST", headers, body: peer.localDescription.sdp }).catch((error) => {
      throw new Away(String(error));
    });
    const text = await answer.text();
    if (!open) return;
    if (answer.status === 501 || text === "not found\n") throw new NoCall(text);
    if (!answer.ok) throw new Refused(text.trim());
    timeout = setTimeout(lost, TO_CALL);
    await peer.setRemoteDescription({ type: "answer", sdp: text });
  };
  connect().catch(fail);
  const line = {
    filmed: false,
    send(text) {
      if (channel.readyState !== "open") return;
      if (text.length > peer.sctp.maxMessageSize) throw new SessionError("this is too large for WebRTC; use a WebSocket");
      channel.send(text);
    },
    show: (track) => video.replaceTrack(track ?? null).catch(() => {}),
    hear: (track) => sound.replaceTrack(track ?? null).catch(() => {}),
    close() {
      open = false;
      clearTimeout(timeout);
      clearInterval(looking);
      channel.onclose = channel.onmessage = peer.onconnectionstatechange = null;
      peer.close();
    },
  };
  return line;
}

/** Draws a picture, at most 1280 pixels wide or high. Null if there is nothing to see yet. */
async function paint(picture, canvas = document.createElement("canvas"), most = 1280) {
  if (typeof picture === "string") {
    const image = new Image();
    image.src = picture;
    await image.decode();
    picture = image;
  }
  if (!picture || (picture instanceof HTMLVideoElement && picture.readyState < 2)) return null;
  const width = picture.videoWidth || picture.naturalWidth || picture.width;
  const height = picture.videoHeight || picture.naturalHeight || picture.height;
  if (!width || !height) return null;
  const scale = Math.min(1, most / Math.max(width, height));
  const size = [Math.round(width * scale), Math.round(height * scale)];
  if (canvas.width !== size[0] || canvas.height !== size[1]) [canvas.width, canvas.height] = size;
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.drawImage(picture, 0, 0, canvas.width, canvas.height);
  return canvas;
}

/** A JPEG as a data URL of at most so many letters, or null if there is nothing to see yet. */
async function draw(picture, most = Infinity) {
  if (typeof picture === "string" && picture.length <= most) return picture;
  let canvas = await paint(picture);
  if (!canvas) return null;
  let image;
  for (let size = 1280; ; size *= 0.75) {
    for (const quality of [0.8, 0.6, 0.4]) {
      image = canvas.toDataURL("image/jpeg", quality);
      if (image.length <= most) return image;
    }
    canvas = await paint(canvas, undefined, size * 0.75);
  }
}

async function message(text, pictures, most) {
  const images = (await Promise.all(pictures.map((picture) => draw(picture, most / pictures.length)))).filter(Boolean);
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
