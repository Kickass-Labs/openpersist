// Chat completions over a live session of openpersist. `openpersist connect` puts this file into agents that have no
// live connection of their own.
//
// Such an agent sends the whole conversation with every question. Here a session keeps it: only what is new goes over
// the line, and what the agent has dropped is taken out. The agent sees the same requests and answers as before.
const SERVER = '<WS>/v1/realtime?model=<MODEL>';
const HERE = ['localhost', '127.0.0.1', '[::1]'];
const LONGEST = 20_000; // letters in one text
const MOST = 4096; // tokens in one answer
const SILENCE = 120_000; // milliseconds without a word before we give up
const IDLE = 300_000; // how long a session is kept for the next question
const MODEL = ['assistant', 'call', 'result']; // what only the model or a call can have put there
const NOTE = 200; // letters: what an agent puts in the place of something old is no longer than this

/** Takes the place of the global `fetch`. What does not go to `/chat/completions` at our address passes by. */
export async function fetch(url, init) {
  if (init?.method !== 'POST' || !ours(url)) return globalThis.fetch(url, init);
  const asked = JSON.parse(init.body);
  const key = new Headers(init.headers).get('authorization')?.replace(/^Bearer /i, '') ?? '';
  const stopped = new AbortController(); // ends the wait for the next piece, which could be long
  const signal = init.signal ? AbortSignal.any([init.signal, stopped.signal]) : stopped.signal;
  const parts = answer(asked, key, signal);
  let first;
  try {
    first = await parts.next(); // so that a refusal has its status
  } catch (error) {
    if (init.signal?.aborted) throw error;
    return Response.json({ error: { message: error.message, type: 'server_error' } }, { status: error.status ?? 503 });
  }
  const id = `chatcmpl-${crypto.randomUUID()}`;
  const head = { id, created: Math.floor(Date.now() / 1000), model: asked.model };
  if (!asked.stream) {
    const message = { role: 'assistant', content: null };
    let part = first.value;
    for (; !part.finish; part = (await parts.next()).value) {
      if (part.text) message.content = (message.content ?? '') + part.text;
      if (part.call) (message.tool_calls ??= []).push(part.call);
    }
    await parts.return();
    const choices = [{ index: 0, message, finish_reason: part.finish }];
    return Response.json({ ...head, object: 'chat.completion', choices, usage: part.usage });
  }
  const line = (value) => new TextEncoder().encode(`data: ${typeof value === 'string' ? value : JSON.stringify(value)}\n\n`);
  const chunk = (delta, finish_reason = null) =>
    line({ ...head, object: 'chat.completion.chunk', choices: [{ index: 0, delta, finish_reason }] });
  let calls = 0;
  const body = new ReadableStream({
    async pull(controller) {
      const { value: part } = first ?? (await parts.next());
      if (first) controller.enqueue(chunk({ role: 'assistant', content: '' }));
      first = null;
      if (part.text) controller.enqueue(chunk({ content: part.text }));
      if (part.call) controller.enqueue(chunk({ tool_calls: [{ index: calls++, ...part.call }] }));
      if (!part.finish) return;
      controller.enqueue(chunk({}, part.finish));
      if (asked.stream_options?.include_usage)
        controller.enqueue(line({ ...head, object: 'chat.completion.chunk', choices: [], usage: part.usage }));
      controller.enqueue(line('[DONE]'));
      controller.close();
      await parts.return();
    },
    cancel() {
      stopped.abort();
      return parts.return();
    },
  });
  return new Response(body, { headers: { 'Content-Type': 'text/event-stream' } });
}

/** If a request to this address takes the live connection. */
export function ours(url) {
  const [a, b] = [new URL(url), new URL(SERVER)];
  const host = a.hostname === b.hostname || (HERE.includes(a.hostname) && HERE.includes(b.hostname));
  return host && a.port === b.port && a.pathname.endsWith('/chat/completions');
}

const sessions = [];

/** The answer in parts: `{text}`, `{call}`, and at the end `{finish, usage}`. */
async function* answer(asked, key, signal) {
  const { rules, items } = split(asked.messages);
  signal?.throwIfAborted();
  const best = sessions
    .filter((s) => !s.busy && s.key === key)
    .map((s) => ({ s, kept: s.rules === rules ? 1 + s.compare(items).kept : 0 }))
    .sort((a, b) => b.kept - a.kept)[0];
  let session = best?.s;
  if (!session || (!best.kept && sessions.length < 4)) sessions.push((session = new Session(key)));
  session.busy = true;
  clearTimeout(session.timer);
  const stop = () => session.wake();
  signal?.addEventListener('abort', stop);
  let done = false;
  try {
    for (let again = true; ; ) {
      try {
        await session.agree(rules, items, asked.tools ?? []);
        for await (const part of session.answer(asked, signal)) {
          again = false;
          yield part;
        }
        done = true;
        return;
      } catch (error) {
        if (!error.broken || !again) throw error; // what it already wrote may have been done, so it must not begin anew
        again = false;
      }
    }
  } finally {
    signal?.removeEventListener('abort', stop);
    if (!done) session.stop();
    session.busy = false;
    session.timer = setTimeout(() => session.leave(), IDLE);
    session.timer.unref?.();
  }
}

class Session {
  constructor(key) {
    Object.assign(this, { key, rules: '', held: [], busy: false });
  }

  /** Which items the session can keep, which have to go, and which are new. New ones can only go to the end. */
  compare(items, end = this.held.length) {
    const kept = new Set();
    let from = 0;
    let at = 0;
    let since = -1; // where the agent's shortened texts begin, until something that we hold follows
    for (; at < items.length; at++) {
      const found = this.held.findIndex((held, i) => i >= from && i < end && same(held, items[at]));
      if (found >= 0) {
        if (since >= 0) {
          const short = items.slice(since, at).map((item) => item.text).join('\n');
          for (let i = from; i < found; i++) {
            if (!['user', 'note'].includes(this.held[i].kind)) continue;
            if (!short.includes(this.held[i].text)) return this.compare(items, i); // it says something else now
            kept.add(i);
          }
        }
        since = -1;
        kept.add(found);
        from = found + 1;
      } else if (this.replaces(items, at, from, end)) {
        if (since < 0) since = at;
      } else break;
    }
    if (since >= 0) at = since;
    // A result stays with its call.
    this.held.forEach((held, i) => {
      if (held.kind === 'result' && this.held.some((h, j) => h.kind === 'call' && h.call === held.call && kept.has(j))) kept.add(i);
    });
    return { kept: kept.size, gone: this.held.filter((_, i) => !kept.has(i)), added: items.slice(at) };
  }

  /** Agents shorten what is old: a word in the place of a picture. That is left out if an answer follows that we hold. */
  replaces(items, at, from, end) {
    const item = items[at];
    if (item.kind === 'picture' || item.kind === 'call') return false;
    const held = this.held.slice(from, end);
    const words = held.reduce((text, old) => (old.kind === 'user' ? text.replace(old.text, () => '') : text), item.text ?? '');
    const short = item.kind === 'result' ? this.held.some((h) => h.kind === 'result' && h.call === item.call) : words.length <= NOTE;
    return short && items.slice(at + 1).some((next) => held.some((old) => MODEL.includes(old.kind) && same(old, next)));
  }

  async agree(rules, items, tools) {
    if (this.socket?.readyState !== WebSocket.OPEN) await this.open();
    while (this.answering) await this.event();
    const functions = tools.map((tool) => ({ type: 'function', ...tool.function, strict: undefined }));
    const settings = JSON.stringify([rules, functions]);
    if (settings !== this.settings)
      this.send('session.update', { session: { type: 'realtime', output_modalities: ['text'], instructions: rules, tools: functions } });
    Object.assign(this, { rules, settings });
    const { gone, added } = this.compare(items);
    for (const item of gone) {
      const withCall = item.kind === 'result' && gone.some((other) => other.kind === 'call' && other.call === item.call);
      if (!withCall) this.send('conversation.item.delete', { item_id: item.id });
    }
    this.held = this.held.filter((item) => !gone.includes(item));
    for (const item of added) this.add(item);
  }

  add(item) {
    const id = `chat_${crypto.randomUUID().replaceAll('-', '').slice(0, 20)}`;
    const message = (role, ...content) => ({ type: 'message', id, role, content });
    const text = (words) => cut(words).map((piece) => ({ type: 'input_text', text: piece }));
    let sent;
    if (item.kind === 'picture') sent = message('user', { type: 'input_image', image_url: item.url });
    else if (item.kind === 'user') sent = message('user', ...text(item.text));
    else if (item.kind === 'assistant')
      sent = message('assistant', ...cut(item.text).map((piece) => ({ type: 'output_text', text: piece })));
    else if (item.kind === 'note') sent = message('system', ...text(item.text));
    else if (item.kind === 'result' && this.held.some((held) => held.kind === 'call' && !held.noted && held.call === item.call))
      sent = { type: 'function_call_output', id, call_id: item.call, output: item.text.slice(0, LONGEST) };
    // A session takes no calls that it did not make itself, such as those from before a break.
    else if (item.kind === 'call') sent = message('system', ...text(`You called ${item.name} with ${item.arguments}`));
    else sent = message('system', ...text(`The result of your call: ${item.text}`));
    this.held.push({ ...item, id, noted: item.kind === 'call' });
    this.send('conversation.item.create', { item: sent });
  }

  async *answer(asked, signal) {
    const event_id = `ask_${crypto.randomUUID()}`;
    const form = asked.response_format?.json_schema;
    let choice = asked.tool_choice ?? 'auto';
    if (choice.function) choice = { type: 'function', name: choice.function.name };
    const response = {
      tool_choice: asked.tools?.length ? choice : 'none',
      max_output_tokens: Math.min(asked.max_completion_tokens ?? asked.max_tokens ?? MOST, MOST),
    };
    if (form && !asked.tools?.length) {
      // The arguments of a call always fit its form.
      const answer = { type: 'function', name: 'answer', description: form.description ?? 'Gives your answer.', parameters: form.schema };
      Object.assign(response, { tools: [answer], tool_choice: { type: 'function', name: 'answer' } });
    }
    if (asked.parallel_tool_calls === false) response.parallel_tool_calls = false;
    this.answering = true;
    this.send('response.create', { response, frame_after: null, event_id });
    let [event, text, trouble, calls] = [{}, '', '', 0];
    while (this.answering) {
      event = await this.event(signal);
      if (event.type === 'response.output_text.delta') {
        text += event.delta;
        yield { text: event.delta };
      } else if (event.type === 'response.function_call_arguments.done' && response.tools) {
        this.held.pop();
        this.send('conversation.item.delete', { item_id: event.item_id });
        yield { text: event.arguments };
      } else if (event.type === 'response.function_call_arguments.done') {
        const { name, call_id } = event;
        calls++;
        yield { call: { id: call_id, type: 'function', function: { name, arguments: event.arguments } } };
      } else if (event.type === 'error') {
        trouble = event.error.message;
        if (event.error.event_id === event_id) this.answering = false;
      }
    }
    const { status = 'failed' } = event.response ?? {};
    const usage = event.response?.usage ?? {};
    if (status === 'failed' || status === 'cancelled') throw failure(`The model gave no answer. ${trouble}`.trim());
    yield {
      finish: status === 'incomplete' ? 'length' : calls ? 'tool_calls' : 'stop',
      usage: { prompt_tokens: usage.input_tokens ?? 0, completion_tokens: usage.output_tokens ?? 0, total_tokens: usage.total_tokens ?? 0 },
    };
  }

  async open() {
    Object.assign(this, { rules: '', settings: '', held: [], answering: false, events: [] });
    const socket = new WebSocket(SERVER, this.key ? { headers: { Authorization: `Bearer ${this.key}` } } : undefined);
    this.socket = socket;
    socket.onmessage = ({ data }) => (this.events.push(JSON.parse(data)), this.wake());
    await new Promise((opened, failed) => {
      socket.onopen = opened;
      socket.onclose = socket.onerror = () => failed(failure('openpersist did not take the connection. Is it running, and is the key right?'));
    });
    socket.onclose = socket.onerror = () => this.wake();
  }

  /** The next event. The answer's own pieces come here too, so nothing is read twice. */
  async event(signal) {
    const end = Date.now() + SILENCE;
    while (!this.events.length) {
      signal?.throwIfAborted();
      if (this.socket.readyState !== WebSocket.OPEN) {
        this.answering = false;
        throw Object.assign(failure('The connection to openpersist broke.'), { broken: true });
      }
      if (Date.now() >= end) {
        this.leave();
        throw failure('The model took too long to answer.');
      }
      let timer;
      await new Promise((wake) => ((this.wake = wake), (timer = setTimeout(wake, end - Date.now()))));
      clearTimeout(timer);
    }
    signal?.throwIfAborted();
    const event = this.events.shift();
    if (event.type === 'response.done') this.answering = false;
    // What the model wrote is in the session too, also when nobody waits for it.
    const { item_id: id, call_id: call, name, text } = event;
    if (event.type === 'response.output_text.done') this.held.push({ kind: 'assistant', text, id });
    if (event.type === 'response.function_call_arguments.done') this.held.push({ kind: 'call', call, name, arguments: event.arguments, id });
    return event;
  }

  wake() {}

  send(type, fields) {
    this.socket.send(JSON.stringify({ type, ...fields }));
  }

  /** Nobody waits for the rest of the answer. What was written of it goes, before the next question. */
  stop() {
    if (this.answering && this.socket.readyState === WebSocket.OPEN) this.send('response.cancel');
    else if (this.answering) this.leave();
  }

  leave() {
    this.answering = false;
    this.held = [];
    this.socket?.close();
  }
}

const failure = (message, status) => Object.assign(new Error(message), { status });

const cut = (text) => Array.from({ length: Math.ceil(text.length / LONGEST) || 1 }, (_, i) => text.slice(i * LONGEST, (i + 1) * LONGEST));

function same(a, b) {
  if (a.kind !== b.kind) return false;
  if (a.kind === 'picture') return a.url === b.url;
  if (a.kind === 'call') return a.call === b.call;
  return a.call === b.call && a.text.trim() === b.text.trim();
}

/** The messages as a session keeps them: the rules, then each text, picture, call and result as one item. */
function split(messages) {
  const words = (content) =>
    typeof content === 'string' ? content : (content ?? []).filter((part) => part.type === 'text').map((part) => part.text).join('\n');
  const items = [];
  let rules = '';
  for (const { role, content, tool_calls, tool_call_id } of messages) {
    if (role === 'system' || role === 'developer') {
      if (!rules && !items.length && words(content).length <= LONGEST) rules = words(content);
      else items.push({ kind: 'note', text: words(content) });
    } else if (role === 'tool') items.push({ kind: 'result', call: tool_call_id, text: words(content) });
    else if (role === 'assistant') {
      if (words(content)) items.push({ kind: 'assistant', text: words(content) });
      for (const call of tool_calls ?? []) items.push({ kind: 'call', call: call.id, ...call.function });
    }
    if (role !== 'user') continue;
    for (const part of typeof content === 'string' ? [{ type: 'text', text: content }] : content) {
      if (part.type === 'image_url') items.push({ kind: 'picture', url: part.image_url.url });
      else if (part.text) items.push({ kind: 'user', text: part.text });
    }
  }
  return { rules, items };
}
