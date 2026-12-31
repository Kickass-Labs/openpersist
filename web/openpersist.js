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

const KEEP_TRYING = 86_400_000; // milliseconds to go on connecting again after the connection breaks
const SOON = 120_000; // milliseconds of trying every 2 seconds
const SELDOM = 10_000; // milliseconds between two tries after that
const OPEN_TIMEOUT = 10_000;
const AGAIN_TIMEOUT = 5_000; // once it has worked, because a request sent while the network was away may never arrive
const FRAME_TIMEOUT = 20_000; // milliseconds for a frame to arrive
const RATE = 24_000;
const TO_CALL = 6_000; // milliseconds for a WebRTC connection to come about, before a WebSocket is used instead
const TAIL = 200; // milliseconds
const SURE = 8; // milliseconds that the time of a frame may be wrong
const TRIES = 3; // how often WebRTC may fail in a row once it has worked
const LISTEN = 500; // milliseconds between looks at whether the connection is still alive. The server shows it every second
const LOST = 8; // looks in a row without a sign of life after which it is made again
const LATE = 3_000; // milliseconds without a connection after which a call that never got here is out of date
const LEAD = 10; // seconds of sound kept that nobody has noticed speech in: a dead line takes a while to be noticed
const MOST_SOUND = 60; // seconds kept while there is no connection. What is older is no longer meant for now
const MOST_SHOWN = 20; // pictures that are kept to compare a click with
const MOST_HELD_BACK = 2; // calls in a row that don't run because the screen changed where they aimed
const MOST = 180_000; // letters of pictures in one event over WebRTC, which takes 256 KB at once
const MOST_TEXT = 20_000; // letters of a result that a server takes
const MOST_SAID = 19_000; // letters of what came of a function in the background, which goes out as a message
const STARTED = "started, and it runs in the background. You are told when it has ended";
const STILL_RUNNING = "it is already running with these arguments. You are told when it has ended";
const CALLED_OFF = "not carried out: the app stopped this answer";
const TALKED_OVER = "not carried out: the user spoke up first";
const TOO_LATE = "not carried out: the connection broke before this arrived, and the screen may have changed since";
const CHANGED_THERE = "not done: the screen changed at that place before it could happen. Look at it again";
const UNKNOWN =
  "unknown: the app was restarted, so this may or may not have happened. Check before doing it again";

export class SessionError extends Error {}

/**
 * Opens a session, or picks up an earlier one if you give its id as `session`.
 *
 * `key` is a function that gets a fresh short-lived key from your own server, because each connection needs one.
 * Leave it out for a server without keys. A tool is `{name, description, parameters, run}`, where `parameters` is
 * a JSON Schema and `run` takes the arguments as one object. One with `once: true` reports something that the model
 * sees, and is called once each time that becomes true. One with `aims: true` does something at the place `x`, `y`, from
 * 0 to 1000: it only runs if the picture still looks the same there as when the model decided. `aims: [1280, 720]` says
 * what `x` and `y` are at the right and at the lower edge instead. With `transport: "webrtc"`, video and sound take less of
 * the line and cope with a bad one; where that can't connect, it goes on over a WebSocket by itself. A `pause` in
 * speech of this many seconds starts an answer; with null, only `answer` does. With `early`, the model can also call
 * your functions while someone is still speaking: it is asked again after this many seconds of new speech, such as 0.3.
 * `language`, such as "de", helps to write speech down; without it, the server finds out which one is spoken.
 * With `background: true`, the model doesn't wait for a tool, and is told once it has ended. `oneAtATime` lets the model
 * call one function and see what came of it before the next; `screens: 1` shows it only the newest screen. `rate` is the
 * sample rate of what you give to `hear`. With `notes: false`, the model doesn't read openpersist's notes on when to act
 * and when to wait while it watches or listens. With `duplex: true`, speaking or `say` doesn't stop the model: what was said
 * joins the answer that is being written, and is answered while your functions still run. With a `voice`, answers come as
 * speech, which `speak` plays: "F1" to "F5" are higher ones, and "M1" to "M5" lower ones.
 *
 * It also runs in Node 22 or newer. There, `watch` and `see` take JPEGs or PNGs as bytes, and
 * `hear` takes the sound.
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
  #hurry = null; // ends the pause before the next try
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
  #calledOff = new Map(); // calls that something came before, and what the model is told
  #unfinished = new Map(); // the names of those without a result, by id
  #running = ""; // the call that is being carried out
  #answering = false; // whether an answer is being written
  #text = { id: "", soFar: "" }; // what is being written, as far as it came
  #items = []; // the last that we were told of, by id
  #stopping = false; // whether the server may not know yet that everything is to stop
  #talking = false; // whether someone speaks, and gets an answer once they stop
  #hearing;
  #wordAt = 0; // when the server last sent something
  #newest = ""; // the picture that was shown last
  #decidedOn = ""; // the same when the answer that is being written began
  #shown = new Map(); // the last few, by what the server calls them
  #heldBack = 0; // calls in a row that did not run because the screen changed where they aimed
  #beside = new Set(); // what runs in the background, with its arguments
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
  #player = null; // what plays the answers aloud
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
    rate = RATE,
    oneAtATime = false,
    screens,
    notes = true,
    duplex = false,
    voice = "",
  }) {
    if (!["websocket", "webrtc"].includes(transport)) throw new SessionError('transport must be "websocket" or "webrtc"');
    if (early !== null && pause === null) throw new SessionError("early needs a pause, because something has to end what is said");
    const turns = pause === null ? null : { type: "server_vad", silence_duration_ms: Math.round(pause * 1000) };
    if (early !== null) turns.early_response_ms = Math.round(early * 1000);
    this.transport = transport; // the one in use: "webrtc" becomes "websocket" where it can't connect
    this.id = session;
    this.model = model;
    this.#options = { server: server.replace(/\/$/, ""), key, pause, early, rate, duplex };
    this.#hearing = new Hearing(rate, pause !== null);
    this.#tools = new Map(tools.map((tool) => [tool.name, tool.aims ? aiming(tool) : tool]));
    this.#settings = {
      type: "realtime",
      tools: [...this.#tools.values()].map(({ name, description = "", parameters = { type: "object", properties: {} }, once }) => ({
        type: "function",
        name,
        description,
        parameters,
        ...(once && { once }),
      })),
      audio: {
        input: {
          format: { type: "audio/pcm", rate },
          turn_detection: turns,
        },
      },
    };
    if (oneAtATime) this.#settings.parallel_tool_calls = false;
    if (screens !== undefined) this.#settings.screens = screens;
    if (!notes) this.#settings.notes = false;
    if (duplex) this.#settings.duplex = true;
    if (voice) {
      this.#settings.output_modalities = ["audio"];
      this.#settings.audio.output = { voice };
    }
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
      this.#hearing.add(null);
      this.#sendSound();
      if (this.#line?.heard) await this.#send("input_audio_buffer.commit");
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

  /** Sends sound: 16-bit mono samples, as an ArrayBuffer, a typed array or a Buffer. `listen` does it for a microphone.
   * While the connection is broken, the last minute is kept for later. */
  async hear(pcm) {
    if (this.#failure) throw this.#failure;
    if (this.transport === "webrtc") throw new SessionError("over WebRTC, sound comes from `listen`");
    this.#heard = true;
    this.#hearing.add(bytesOf(pcm).slice()); // a copy, because the caller may use its own again
    this.#sendSound();
  }

  /** Shows one new frame: a video, canvas or image element, a data URL, or the bytes of a JPEG or PNG. The model looks at the newest one. */
  async see(picture) {
    const image = await draw(picture, this.#most);
    if (!image) return;
    this.#seen = image;
    await this.#remember(image);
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
   * Returns a function that stops it. While the connection is broken, the last minute is kept for later. */
  async listen(stream) {
    if (this.#failure) throw this.#failure;
    if (!globalThis.AudioContext) throw new SessionError("there is no microphone here; send the sound with `hear`");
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
      const module = URL.createObjectURL(new Blob([recorderAt(this.#options.rate)], { type: "text/javascript" }));
      await context.audioWorklet.addModule(module).finally(() => URL.revokeObjectURL(module));
      const recorder = new AudioWorkletNode(context, "recorder", { numberOfOutputs: 0 });
      recorder.port.onmessage = ({ data }) => {
        this.#heard = true;
        this.#hearing.add(new Uint8Array(data));
        this.#sendSound();
      };
      context.createMediaStreamSource(stream).connect(recorder);
      await context.resume();
      this.#microphone = track; // which WebRTC takes as it is
      this.#listenOverCall();
    } catch (error) {
      stop();
      throw error;
    }
    return stop;
  }

  /** Plays the answers aloud. Browsers only allow it after the user pressed something. It stops as soon as someone speaks,
   * and the model is told how much was heard. Returns a function that stops it for good. */
  async speak() {
    if (this.#failure) throw this.#failure;
    if (!this.#settings.output_modalities) throw new SessionError('to have answers spoken, connect with a voice, such as voice: "F1"');
    if (this.#player) throw new SessionError("this session is speaking already");
    const player = (this.#player = new Player());
    const stop = this.#keep(() => {
      this.#player = null;
      player.close();
    });
    await player.goOn();
    return stop;
  }

  /** Someone speaks, so what is playing stops. With `duplex` only until the server knows whether that was words. */
  #listenUp() {
    if (!this.#player) return;
    if (!this.#options.duplex) return this.#beQuiet();
    const [id, ms] = this.#player.hold() ?? [null, 0];
    this.#sendNow("output_audio_buffer.paused", { item_id: id, audio_end_ms: ms });
  }

  #beQuiet() {
    const where = this.#player?.clear();
    if (where) this.#sendNow("conversation.item.truncate", { item_id: where[0], content_index: 0, audio_end_ms: where[1] });
  }

  /** Over WebRTC, the microphone is a track of its own. What was kept from before goes ahead of it. */
  #listenOverCall() {
    if (!this.#line?.hear) return;
    this.#sendSound();
    this.#line.hear(this.#microphone);
    this.#line.heard = this.#microphone !== null;
  }

  #sendSound() {
    if (!this.#line) return;
    for (let piece; (piece = this.#hearing.next()); ) {
      if (this.#line.heard) continue; // it goes there by itself, and is only kept here
      if (piece.pcm === null) this.#sendNow("input_audio_buffer.commit");
      else this.#sendNow("input_audio_buffer.append", { audio: base64(piece.pcm) });
    }
  }

  /** Stops the answer that is being written, and what it called that hasn't begun yet. */
  async stop() {
    const waiting = this.#callOff(CALLED_OFF);
    if (waiting) {
      this.#mustGoOn = false;
      if (!this.#answering) {
        // Else the end of that answer says so.
        this.#owed = false;
        for (const ask of this.#asks) {
          if (!ask.heard) continue;
          this.#asks.delete(ask);
          ask.resolve("");
        }
      }
    }
    this.#stopping = this.#line !== null;
    await this.#send("response.cancel");
    this.#beQuiet();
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
    globalThis.addEventListener?.("offline", offline);
    this.#keep(() => globalThis.removeEventListener?.("offline", offline));
    const online = () => this.#hurry?.();
    globalThis.addEventListener?.("online", online);
    this.#keep(() => globalThis.removeEventListener?.("online", online));
    this.#stayConnected().catch((error) => this.#fail(error));
    await this.#ready();
  }

  async #stayConnected() {
    let brokeAt = 0;
    let wait = 250;
    while (!this.#failure) {
      let error;
      const { code, reason } = await this.#connection().catch((e) => ({ code: 0, reason: String((error = e)?.message ?? e) }));
      const wasReady = this.#line !== null;
      this.#line = null;
      this.#answering = this.#talking = this.#stopping = false;
      if (wasReady && !this.#failure) this.#tell("disconnected", { type: "disconnected" });
      this.#arrived();
      if (this.#failure) return;
      // Once it has worked, a server that can't be reached is just away.
      if ((error instanceof NoCall || (error instanceof Away && !this.#calledOnce)) && this.#giveUpCalling()) continue;
      if (error instanceof SessionError) throw error;
      if (wasReady) [brokeAt, wait] = [Date.now(), 250];
      if (code >= 4000) throw new SessionError(reason || `the server ended the session (${code})`);
      if (!this.#began || Date.now() >= brokeAt + KEEP_TRYING) {
        if (error instanceof Refused) throw new SessionError(reason);
        // Browsers don't tell a page why a WebSocket was refused.
        throw new SessionError(reason || `no connection to ${this.#options.server}. Check the address, the model's name, the key, and whether this page may connect`);
      }
      await new Promise((resolve) => {
        this.#hurry = resolve;
        setTimeout(resolve, wait * (0.5 + Math.random() / 2));
      });
      wait = Math.min(2 * wait, Date.now() - brokeAt < SOON ? 2000 : SELDOM);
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
    const query = new URLSearchParams({
      ...(this.model && { model: this.model }),
      ...(this.id && { session: this.id }),
      ...(this.transport === "websocket" && { alive: 1 }),
    });
    let line;
    let session;
    let lookUp = null; // what the server says about something that was said
    let timeout;
    try {
      return await new Promise((resolve, reject) => {
        this.#end = resolve;
        timeout = setTimeout(() => resolve({ code: 1006 }), this.#began ? AGAIN_TIMEOUT : OPEN_TIMEOUT);
        const take = (data) => {
          const event = JSON.parse(data);
          if (event.type === "session.alive") return void (this.#line && (this.#wordAt = Date.now()));
          try {
            if (this.#line) return this.#take(event);
            if (event.type === "session.created") {
              this.id = event.session.id;
              this.model = event.session.model;
              line.send(JSON.stringify({ type: "session.update", session: this.#settings }));
            } else if (lookUp) {
              if (["error", "conversation.item.retrieved"].includes(event.type)) lookUp(event.item);
            } else if (event.type === "error") {
              reject(new SessionError(event.error.message));
            } else if (event.type === "session.updated") {
              session = event.session;
              const ask = (id) =>
                new Promise((resolve) => {
                  lookUp = resolve;
                  line.send(JSON.stringify({ type: "conversation.item.retrieve", item_id: id }));
                });
              this.#lookBack(ask, session.last_item_id).then(ready).catch(reject);
            }
          } catch (error) {
            reject(error);
          }
        };
        const ready = ({ lost, missed }) => {
          clearTimeout(timeout);
          for (const id of lost) line.send(JSON.stringify({ type: "conversation.item.delete", item_id: id }));
          lookUp = null;
          // The server answers by itself once it has heard all of it.
          const speaking = this.#hearing.talks().length > 0 && this.#options.pause !== null;
          this.#hearing.again();
          this.#line = line;
          this.#connectedAt = Date.now();
          if (line.show) [this.#calledOnce, this.#failedCalls] = [true, 0];
          line.show?.(this.#film?.track);
          this.#listenOverCall();
          this.#reported.clear();
          if (missed) this.#complete(missed);
          this.#catchUp(session.unconfirmed_calls, speaking);
          this.#began = true;
          this.#player?.goOn(); // it may have been held on the old connection
          this.#waiting.splice(0).forEach(({ resolve }) => resolve());
          this.#tell("connected", { type: "connected" });
        };
        line = (this.transport === "webrtc" ? call : dial)(server, query, secret, take, resolve, reject);
      });
    } finally {
      clearTimeout(timeout);
      this.#end = null;
      line?.close();
    }
  }

  /** What the server only had as sound, which it lost with the connection, so that it has to be said again. And an
   * answer in words that was complete before the line broke, or before anyone had noticed that. */
  async #lookBack(lookUp, newest) {
    const last = this.#began && newest && !this.#items.includes(newest) ? await lookUp(newest) : null;
    const answer = last?.type === "message" && last.role === "assistant";
    const lost = [];
    for (const id of this.#hearing.talks()) {
      const item = await lookUp(id);
      if (!item) continue; // it was still being said
      if (item.content.some((part) => part.transcript)) this.#hearing.written(id);
      else lost.push(id);
    }
    if (answer) for (const id of lost.splice(0)) this.#hearing.written(id); // from the sound itself
    return { lost, missed: answer && this.#owed && last.status === "completed" ? last : null };
  }

  /** Passes on an answer that the line swallowed, or the rest of it. */
  #complete(item) {
    const text = item.content.map(wordsOf).join("");
    const soFar = this.#text.id === item.id ? this.#text.soFar : "";
    for (const ask of this.#asks) ask.heard = !this.#unsaved.has(ask.id);
    const about = { item_id: item.id, content_index: 0 };
    this.#take({ type: "response.output_text.delta", ...about, delta: text.slice(soFar.length) });
    this.#take({ type: "response.output_text.done", ...about, text });
    const response = { id: "", status: "completed", status_details: null, output: [item], usage: null };
    this.#take({ type: "response.done", response });
    this.#owed = this.#unsaved.size > 0; // what was said since
  }

  /** Tells the server what it missed, and asks again for an answer that never came. */
  #catchUp(calls, speaking) {
    this.#moreToCome = false;
    this.#lastShown = "";
    if (this.#seen && !this.#source) this.#sendNow("input_image_buffer.append", { image: this.#seen });
    for (const item of this.#unsaved.values()) this.#sendNow("conversation.item.create", { item, event_id: item.id });
    this.#sendSound();
    let neverSeen = calls.filter((call) => !this.#results.has(call.call_id));
    if (this.#began && Date.now() - this.#wordAt > LATE) {
      for (const call of neverSeen) if (!this.#tools.get(call.name)?.once) this.#results.set(call.call_id, TOO_LATE);
      neverSeen = neverSeen.filter((call) => !this.#results.has(call.call_id));
    }
    this.#wordAt = Date.now();
    for (const { call_id: id } of calls) {
      if (!this.#began && !this.#results.has(id)) this.#results.set(id, UNKNOWN); // given to a page that is gone
      this.#report(id);
    }
    if (this.#began && neverSeen.length) {
      this.#queue(neverSeen); // they never got here, so they can still be carried out
    } else if (this.#owed || calls.length) {
      this.#owed = true;
      this.#mustGoOn = !speaking;
      if (calls.every((call) => this.#results.get(call.call_id) != null)) this.#goOn();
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
    if (this.#options.duplex && item.role === "user") this.#callOff(TALKED_OVER);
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
    this.#wordAt = Date.now();
    if (event.type === "response.output_audio.delta") this.#player?.add(event.item_id, event.delta);
    if (event.type === "conversation.item.truncated") this.#player?.drop(event.item_id);
    if (event.type === "output_audio_buffer.resume") this.#player?.goOn();
    if (["response.output_text.delta", "response.output_audio_transcript.delta"].includes(event.type)) {
      this.#text = { id: event.item_id, soFar: (this.#text.id === event.item_id ? this.#text.soFar : "") + event.delta };
    }
    if (event.type === "conversation.item.done") {
      this.#items = [...this.#items.slice(-99), event.item.id];
      this.#unsaved.delete(event.item.id);
    }
    if (event.type === "response.created") {
      this.#answering = true;
      this.#decidedOn = this.#newest;
      for (const ask of this.#asks) [ask.heard, ask.since] = [!this.#unsaved.has(ask.id), 0];
    }
    if (event.type === "response.joined") {
      for (const ask of this.#asks) {
        if (event.item_ids.includes(ask.id) && !ask.heard) [ask.heard, ask.since] = [true, event.output_from];
      }
    }
    if (event.type === "input_audio_buffer.speech_started") {
      this.#hearing.started(event.item_id);
      this.#listenUp();
      if (this.#options.early === null && !this.#options.duplex) {
        // It may be "stop", so what waits for its turn doesn't begin any more.
        this.#talking = true;
        this.#callOff(TALKED_OVER);
      }
    }
    if (/transcription\.(completed|failed)$/.test(event.type)) this.#hearing.written(event.item_id);
    if (event.type === "input_audio_buffer.committed") {
      this.#hearing.committed(event.item_id);
      this.#owed = true;
      if (this.#options.duplex) this.#callOff(TALKED_OVER);
      if (this.#talking) this.#talking = this.#mustGoOn = false; // the server answers by itself now
    }
    if (event.type === "input_image_buffer.appended" && event.client_event_id === this.#onItsWay) this.#arrived();
    if (event.type === "response.function_call_arguments.done") {
      this.#moreToCome = true; // the next one may still be on its way
      // The answer may have begun again with a newer picture, or waited for one.
      this.#queue([{ ...event, decidedOn: this.#shown.get(event.picture) }]);
    }
    if (event.type === "response.done") {
      this.#moreToCome = this.#answering = false;
      if (event.response.status_details?.reason === "client_cancelled") this.#stopping = false;
      if (event.response.status === "completed") this.#hearing.answered();
      this.#answered(event.response);
    }
    if (event.type === "error") {
      if (event.error.code === "response_cancel_not_active") this.#stopping = false;
      this.#refused(event.error);
    }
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
      for (const call of calls) this.#calledOff.set(call.call_id, CALLED_OFF);
      this.#mustGoOn = false;
    }
    if (details?.reason === "turn_detected") return; // someone spoke, and gets an answer once they stop
    const words = (items) => items.flatMap((item) => (item.content ?? []).map(wordsOf)).join("");
    const text = words(output);
    // It keeps watching, and an answer is still to come. With nothing to watch, that was all.
    if (!text && status === "completed" && (this.#seen || this.#source)) return;
    this.#owed = false;
    for (const ask of this.#asks) {
      if (!ask.heard) continue;
      this.#asks.delete(ask);
      if (status === "failed") ask.reject(new SessionError(details.error.message));
      else ask.resolve(words(output.slice(ask.since)));
    }
  }

  // Your functions, one after another

  #queue(calls) {
    this.#owed = this.#mustGoOn = !this.#stopping;
    for (const call of calls.filter((call) => !this.#results.has(call.call_id))) {
      this.#results.set(call.call_id, null);
      this.#unfinished.set(call.call_id, call.name);
      if (this.#stopping) this.#calledOff.set(call.call_id, CALLED_OFF);
      this.#queued++;
      const decidedOn = call.decidedOn ?? this.#decidedOn;
      this.#working = this.#working.then(async () => {
        this.#results.set(call.call_id, this.#failure ? UNKNOWN : await this.#run(call, decidedOn));
        this.#unfinished.delete(call.call_id);
        this.#running = "";
        this.#report(call.call_id);
        this.#queued--;
      });
    }
    this.#working = this.#working.then(() => {
      if (this.#queued === 0 && !this.#moreToCome) return this.#goOn();
    });
  }

  /** The calls that have not begun won't. Returns whether there are any, or one that is running. */
  #callOff(why) {
    let some = false;
    for (const [id, name] of this.#unfinished) {
      if (this.#tools.get(name)?.once) continue; // it only reports something
      some = true;
      if (id !== this.#running && !this.#calledOff.has(id)) this.#calledOff.set(id, why);
    }
    return some;
  }

  /** Whether the screen is not the same any more where a call aims. */
  async #hasChanged([right, bottom], { x, y }, before) {
    let changed = false;
    try {
      const now = this.#source ? await draw(await this.#look(), this.#most) : this.#newest;
      changed = Boolean(before && now) && (await differs(before, now, x / right, y / bottom));
    } catch (error) {
      console.warn("not checked whether the screen changed:", error);
    }
    // Something that moves all the time, such as a video, must not keep it from ever being pressed.
    this.#heldBack = changed && this.#heldBack < MOST_HELD_BACK ? this.#heldBack + 1 : 0;
    return this.#heldBack > 0;
  }

  /** What the model is told. A failure is told too, so that it can try something else. */
  async #run({ call_id: id, name, arguments: values }, decidedOn) {
    if (this.#calledOff.has(id)) return this.#calledOff.get(id);
    try {
      const tool = this.#tools.get(name);
      if (!tool) return "failed: there is no such function";
      if (tool.aims && (await this.#hasChanged(tool.aims, JSON.parse(values), decidedOn))) return CHANGED_THERE;
      if (this.#calledOff.has(id)) return this.#calledOff.get(id); // while the screen was looked at
      if (tool.background) return this.#beginBeside(tool, values);
      this.#running = id;
      return await outcome(tool, values);
    } catch (error) {
      console.error(error);
      return `failed: ${String(error).slice(0, 500)}`;
    }
  }

  /** Starts a function that the model doesn't wait for. Models like to repeat one that they see nothing of. */
  #beginBeside(tool, values) {
    const what = `${tool.name} ${values}`;
    if (this.#beside.has(what)) return STILL_RUNNING;
    this.#beside.add(what);
    outcome(tool, values, MOST_SAID)
      .catch((error) => {
        console.error(error);
        return `failed: ${String(error).slice(0, 500)}`;
      })
      .then(async (output) => {
        this.#beside.delete(what);
        if (this.#failure) return; // there is nobody to tell any more
        const text = `${tool.name} has ended. It was called with ${values.slice(0, 500)}, and this came of it:\n${output}`;
        this.#owed = true;
        await this.#say({ ...(await message(text, [])), role: "system" });
        if (this.#mustGoOn) return; // an answer is asked for anyway, once the functions before it are done
        this.#mustGoOn = true;
        await this.#goOn();
      })
      .catch((error) => console.warn("the session ended before it could be told:", error));
    return STARTED;
  }

  #report(id) {
    if (!this.#line || this.#reported.has(id) || this.#results.get(id) == null) return;
    this.#reported.add(id);
    this.#sendNow("conversation.item.create", {
      item: { type: "function_call_output", call_id: id, output: this.#results.get(id) },
    });
  }

  async #goOn() {
    if (!this.#mustGoOn || !this.#line || this.#talking) return; // without a connection, `#catchUp` does it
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

  async #look() {
    return typeof this.#source === "function" ? await this.#source() : this.#source;
  }

  get #aims() {
    return [...this.#tools.values()].some((tool) => tool.aims);
  }

  /** So that a click can be compared with the picture that the model saw. */
  async #remember(image) {
    this.#newest = image;
    if (!this.#aims) return;
    const id = await named(image);
    if (!id) return;
    this.#shown.delete(id);
    this.#shown.set(id, image);
    if (this.#shown.size > MOST_SHOWN) this.#shown.delete(this.#shown.keys().next().value);
  }

  /** The next frame of the video for WebRTC. */
  async #shoot() {
    try {
      const picture = await paint(await this.#look(), this.#film?.canvas);
      if (!picture || !this.#source) return;
      if (this.#aims) this.#newest = picture.toDataURL("image/jpeg", 0.8);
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
      const image = await draw(await this.#look(), this.#most);
      if (!image || image === this.#lastShown || !this.#line) return;
      await this.#remember(image);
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

/** Of a part of an answer, written or spoken. */
const wordsOf = (part) => part.text ?? part.transcript ?? "";

/** Plays the answers, and knows at every moment how much of them was heard. */
class Player {
  #context = new AudioContext();
  #pieces = []; // what is planned or playing, in order
  #dropped = []; // items of which more may be on its way
  #newest = null;
  #lengths = new Map(); // seconds of each item that were planned

  add(id, base64Text) {
    this.#newest = id;
    if (this.#dropped.includes(id)) return;
    const bytes = Uint8Array.from(atob(base64Text), (c) => c.charCodeAt());
    const samples = Float32Array.from(new Int16Array(bytes.buffer), (sample) => sample / 32768);
    if (!samples.length) return;
    const buffer = this.#context.createBuffer(1, samples.length, RATE);
    buffer.copyToChannel(samples, 0);
    const from = this.#lengths.get(id) ?? 0;
    this.#lengths.set(id, from + buffer.duration);
    this.#plan({ id, buffer, from });
  }

  #plan(piece) {
    const now = this.#context.currentTime;
    this.#pieces = this.#pieces.filter((earlier) => earlier.at + earlier.buffer.duration > now);
    const last = this.#pieces.at(-1);
    piece.at = Math.max(now, last ? last.at + last.buffer.duration : 0);
    piece.node = Object.assign(this.#context.createBufferSource(), { buffer: piece.buffer });
    piece.node.connect(this.#context.destination);
    piece.node.start(piece.at);
    this.#pieces.push(piece);
  }

  /** Stops for now. Returns what was playing, and how many milliseconds of it were heard, or null if nothing was. */
  hold() {
    const now = this.#context.currentTime;
    this.#context.suspend();
    const piece = this.#pieces.find((piece) => piece.at + piece.buffer.duration > now);
    return piece ? [piece.id, Math.round(1000 * (piece.from + Math.max(0, now - piece.at)))] : null;
  }

  goOn() {
    return this.#context.resume();
  }

  /** Forgets what is waiting, and plays what comes next. Returns the same as `hold`. */
  clear() {
    const where = this.hold();
    for (const id of new Set([this.#newest, ...this.#pieces.map((piece) => piece.id)])) this.drop(id);
    this.goOn();
    return where;
  }

  /** Forgets the rest of one item. What comes behind it moves up. */
  drop(id) {
    this.#dropped = [...this.#dropped.slice(-19), id];
    this.#lengths.delete(id);
    const pieces = this.#pieces;
    if (!pieces.some((piece) => piece.id === id)) return;
    this.#pieces = [];
    for (const piece of pieces) piece.node.stop();
    for (const { id: other, buffer, from } of pieces) if (other !== id) this.#plan({ id: other, buffer, from });
  }

  close() {
    this.#context.close();
  }
}

/** What the model is told that a function returned. */
async function outcome(tool, values, most = MOST_TEXT) {
  const result = await tool.run(JSON.parse(values));
  const text = typeof result === "string" ? result : (JSON.stringify(result) ?? "ok");
  if (text.length <= most) return text;
  console.warn(`${tool.name} returned ${text.length} characters; the model only gets the beginning`);
  const note = `\n[cut off here: this is the beginning of ${text.length} characters]`;
  return text.slice(0, most - note.length).replace(/[\uD800-\uDBFF]$/, "") + note; // no half of an emoji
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
  let looking;
  let silent = 0;
  socket.onclose = end;
  socket.onmessage = ({ data }) => {
    silent = 0;
    // Nobody tells a page that its network has changed and this connection is dead. An older server shows no life.
    if (JSON.parse(data).type === "session.alive") looking ??= setInterval(() => ++silent >= LOST && end({ code: 1006 }), LISTEN);
    take(data);
  };
  return {
    send: (text) => socket.readyState === WebSocket.OPEN && socket.send(text),
    close() {
      clearInterval(looking);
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
    if (type === "session.alive") looking ??= setInterval(() => ++silent >= LOST && lost(), LISTEN);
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
  if (picture instanceof ArrayBuffer || ArrayBuffer.isView(picture)) {
    const text = base64(picture);
    picture = `data:image/${text.startsWith("iVBOR") ? "png" : "jpeg"};base64,${text}`;
  }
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

/** The server saves words and no sound, so what it has not written down yet is lost when the line breaks. Kept here until
 * then. A piece without `pcm` stands where the page said that this was all. */
class Hearing {
  #rate;
  #findsPauses;
  #sent = [];
  #waiting = [];
  #now = ""; // what is being said

  constructor(rate, findsPauses) {
    this.#rate = rate;
    this.#findsPauses = findsPauses;
  }

  add(pcm) {
    this.#waiting.push({ pcm, talk: "" });
    shorten(this.#waiting, MOST_SOUND * this.#rate);
  }

  /** What to send now. It is kept. */
  next() {
    const piece = this.#waiting.shift();
    if (!piece) return null;
    piece.talk = this.#now;
    this.#sent.push(piece);
    if (this.#findsPauses && !this.#now) shorten(this.#sent, LEAD * this.#rate);
    return piece;
  }

  started(id) {
    this.#now = id;
    this.#name(id);
  }

  committed(id) {
    this.#name(id);
    this.#now = "";
  }

  written(id) {
    this.#sent = this.#sent.filter(({ talk }) => talk !== id);
  }

  answered() {
    for (const id of this.talks()) if (id !== this.#now) this.written(id);
  }

  /** What the server may not have in words. */
  talks() {
    return [...new Set(this.#sent.map(({ talk }) => talk))].filter(Boolean);
  }

  /** On a new connection, all that is kept has to be sent once more. */
  again() {
    this.#waiting = [...this.#sent, ...this.#waiting].map(({ pcm }) => ({ pcm, talk: "" }));
    this.#sent = [];
    this.#now = "";
    shorten(this.#waiting, MOST_SOUND * this.#rate);
  }

  #name(id) {
    for (const piece of this.#sent) piece.talk ||= id;
  }
}

/** Drops the oldest sound, but none that would leave fewer than these samples. */
function shorten(pieces, most) {
  let more = -most * 2;
  for (const { pcm, talk } of pieces) if (!talk) more += pcm?.length ?? 0;
  while (pieces.length && !pieces[0].talk && more >= (pieces[0].pcm?.length ?? 0)) more -= pieces.shift().pcm?.length ?? 0;
}

/** A tool that does something at a place, with what the model has to know about `x` and `y`. */
function aiming(tool) {
  const edges = tool.aims === true ? [1000, 1000] : tool.aims;
  const properties = { ...tool.parameters?.properties };
  if (!properties.x || !properties.y) throw new SessionError(`${tool.name}: a function that aims needs x and y`);
  const about = (start, end, edge) => ({ description: `0 at the ${start} edge of the screen, ${edge} at the ${end} edge` });
  properties.x = { ...about("left", "right", edges[0]), ...properties.x };
  properties.y = { ...about("top", "bottom", edges[1]), ...properties.y };
  return { ...tool, aims: edges, parameters: { ...tool.parameters, properties } };
}

/** What the server calls a picture. Only pages that came over HTTPS, or from this computer, can work that out. */
async function named(image) {
  const digest = await globalThis.crypto?.subtle?.digest("SHA-256", new TextEncoder().encode(image));
  return digest && Array.from(new Uint8Array(digest, 0, 8), (b) => b.toString(16).padStart(2, "0")).join("");
}

const NOTICEABLE = 40; // of 255: a JPEG alone differs by less from one picture to the next
const SOME = 0.03; // of the pixels around a place, so that a blinking cursor is no change

/** Whether two pictures of a screen differ around a place, given from 0 to 1 across and down. The same as in
 * client/devices.py. */
async function differs(before, now, x, y) {
  if (before === now) return false;
  const [old, fresh] = await Promise.all([before, now].map(grey));
  if (old.width !== fresh.width || old.height !== fresh.height) return true;
  const { width, height } = old;
  const [wide, tall] = [width / 32, width / 51]; // half of 80 by 50 pixels in a picture 1280 wide
  let all = 0;
  let other = 0;
  for (let row = Math.max(0, Math.round(y * height - tall)); row < Math.min(height, Math.round(y * height + tall)); row++) {
    for (let at = Math.max(0, Math.round(x * width - wide)); at < Math.min(width, Math.round(x * width + wide)); at++) {
      all++;
      if (Math.abs(old.pixels[row * width + at] - fresh.pixels[row * width + at]) >= NOTICEABLE) other++;
    }
  }
  return other > SOME * all || rowMoved(narrow(old), narrow(fresh), y);
}

/** Whether another row of a list is there now. Its button can look the same, so the rest of the row has to tell. Only a
 * row that is now somewhere else counts, or one that was somewhere else before: numbers that change all the time don't. */
function rowMoved(old, fresh, y) {
  const top = Math.round(y * old.height) - 25;
  if (top < 0 || top + 50 > old.height) return false;
  const unlike = (one, two, at, most = Infinity) => {
    let count = 0;
    for (let i = 0; i < 50 * 320 && count <= most; i++) {
      if (Math.abs(one.pixels[top * 320 + i] - two.pixels[at * 320 + i]) > NOTICEABLE) count++;
    }
    return count;
  };
  const here = unlike(old, fresh, top);
  if (here < 20) return false; // pixels: less than the shortest word
  for (let at = 0; at + 50 <= old.height; at++) {
    if (Math.abs(at - top) <= 8) continue;
    if (unlike(old, fresh, at, here / 3) <= here / 3 || unlike(fresh, old, at, here / 3) <= here / 3) return true;
  }
  return false;
}

async function grey(url) {
  const image = new Image();
  image.src = url;
  await image.decode();
  const [width, height] = [image.naturalWidth, image.naturalHeight];
  const context = Object.assign(document.createElement("canvas"), { width, height }).getContext("2d", { willReadFrequently: true });
  context.drawImage(image, 0, 0);
  const { data } = context.getImageData(0, 0, width, height);
  const pixels = new Uint8Array(width * height);
  for (let i = 0; i < pixels.length; i++) pixels[i] = 0.299 * data[4 * i] + 0.587 * data[4 * i + 1] + 0.114 * data[4 * i + 2];
  return { width, height, pixels };
}

/** 320 pixels wide, which is enough to tell words apart, and as high as if it were 1280 wide. */
function narrow({ width, height, pixels }) {
  const tall = Math.round((height * 1280) / width);
  const small = new Uint8Array(320 * tall);
  for (let row = 0; row < tall; row++) {
    const line = Math.floor((row * height) / tall) * width;
    for (let at = 0; at < 320; at++) {
      const [from, to] = [Math.floor((at * width) / 320), Math.max(Math.floor(((at + 1) * width) / 320), Math.floor((at * width) / 320) + 1)];
      let sum = 0;
      for (let i = from; i < to; i++) sum += pixels[line + i];
      small[row * 320 + at] = sum / (to - from);
    }
  }
  return { height: tall, pixels: small };
}

function bytesOf(data) {
  return ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
}

function base64(data) {
  const bytes = bytesOf(data);
  let text = "";
  for (let i = 0; i < bytes.length; i += 32_768) text += String.fromCharCode(...bytes.subarray(i, i + 32_768));
  return btoa(text);
}

/** Runs beside the page: turns what the microphone gives into 16-bit samples at this rate, 0.1 s at a time. */
const recorderAt = (rate) => `
registerProcessor("recorder", class extends AudioWorkletProcessor {
  chunk = new Int16Array(${rate / 10}); filled = 0; place = 0; sum = 0; count = 0;
  process([[samples]]) {
    for (const sample of samples ?? []) {
      this.sum += sample; this.count++;
      for (this.place += ${rate}; this.place >= sampleRate; this.place -= sampleRate) {
        if (this.count) { this.value = this.sum / this.count; this.sum = this.count = 0; }
        this.chunk[this.filled++] = Math.max(-1, Math.min(1, this.value)) * 32767;
        if (this.filled === this.chunk.length) { this.port.postMessage(this.chunk.slice().buffer); this.filled = 0; }
      }
    }
    return true;
  }
});`;
