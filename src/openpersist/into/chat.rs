//! Chat completions over a live session of openpersist. `openpersist connect` puts this file into agents in Rust that
//! have no live connection of their own, beside one for the client that they ask with.
//!
//! Such an agent sends the whole conversation with every question. Here a session keeps it: only what is new goes over
//! the line, and what the agent has dropped is taken out. The agent sees the same requests and answers as before.
#![allow(dead_code, clippy::all, clippy::pedantic)]

use serde_json::{Value, json};
use std::collections::{HashSet, VecDeque};
use std::io::ErrorKind;
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Once};
use std::task::{Context, Poll, Waker};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tungstenite::client::IntoClientRequest;
use tungstenite::http::{HeaderValue, Uri};
use tungstenite::stream::MaybeTlsStream;
use tungstenite::{Error, HandshakeError, Message, WebSocket};

const SERVER: &str = "<WS>/v1/realtime?model=<MODEL>";
const LONGEST: usize = 20_000; // letters in one text
const MOST: u64 = 4096; // tokens in one answer
const SILENCE: Duration = Duration::from_secs(120); // without a word before we give up
const IDLE: Duration = Duration::from_secs(300); // how long a session is kept for the next question
const LOOK: Duration = Duration::from_millis(50); // how often we look if the agent still waits
const ALIVE: Duration = Duration::from_secs(10); // how often a waiting session answers the server's pings
const NOTE: usize = 200; // letters: what an agent puts in the place of something old is no longer than this

/// Why there is no answer, in words for the user.
#[derive(Debug, Clone)]
pub struct Failed {
    pub status: u16,
    pub message: String,
    broken: bool,
}

impl Failed {
    fn new(message: impl Into<String>) -> Self {
        Self { status: 503, message: message.into(), broken: false }
    }

    fn broken() -> Self {
        Self { broken: true, ..Self::new("The connection to openpersist broke.") }
    }

    pub fn body(&self) -> Vec<u8> {
        json!({ "error": { "message": self.message, "type": "server_error" } }).to_string().into_bytes()
    }
}

/// Whether a request goes to the chat completions of our server.
pub fn ours(method: &str, url: &str) -> bool {
    fn place(url: &str) -> Option<(bool, String, u16)> {
        let uri: Uri = url.parse().ok()?;
        let safe = matches!(uri.scheme_str()?, "https" | "wss");
        let host = match uri.host()? {
            "127.0.0.1" | "[::1]" => "localhost",
            host => host,
        };
        Some((safe, host.to_ascii_lowercase(), uri.port_u16().unwrap_or(if safe { 443 } else { 80 })))
    }
    method == "POST" && url.ends_with("/chat/completions") && place(url).is_some() && place(url) == place(SERVER)
}

/// What kind of text the answer to this request is.
pub fn kind(asked: &Value) -> HeaderValue {
    HeaderValue::from_static(if asked["stream"] == true { "text/event-stream" } else { "application/json" })
}

// What the agent reads

#[derive(Default)]
struct Pipe {
    state: Mutex<State>,
    news: Condvar,
    left: AtomicBool, // nobody waits for the rest
}

#[derive(Default)]
struct State {
    pieces: VecDeque<Result<Vec<u8>, Failed>>,
    over: bool,
    waker: Option<Waker>,
}

impl Pipe {
    fn give(&self, piece: Option<Result<Vec<u8>, Failed>>) {
        let mut state = lock(&self.state);
        state.over |= piece.is_none();
        state.pieces.extend(piece);
        if let Some(waker) = state.waker.take() {
            waker.wake();
        }
        self.news.notify_all();
    }
}

/// The body of an answer, piece by piece. Whoever drops it stops the answer.
pub struct Answer(Arc<Pipe>);

impl Answer {
    pub fn ask(asked: Value, key: &str) -> Self {
        let (pipe, key) = (Arc::new(Pipe::default()), key.to_owned());
        let give = pipe.clone();
        thread::spawn(move || {
            if let Err(failed) = answer(&asked, &key, &give) {
                give.give(Some(Err(failed)));
            }
            give.give(None);
        });
        Self(pipe)
    }

    pub fn poll_next(&self, context: &mut Context<'_>) -> Poll<Option<Result<Vec<u8>, Failed>>> {
        let mut state = lock(&self.0.state);
        match state.pieces.pop_front() {
            None if !state.over => {
                state.waker = Some(context.waker().clone());
                Poll::Pending
            }
            piece => Poll::Ready(piece),
        }
    }
}

impl Iterator for Answer {
    type Item = Result<Vec<u8>, Failed>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut state = lock(&self.0.state);
        while state.pieces.is_empty() && !state.over {
            state = self.0.news.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.pieces.pop_front()
    }
}

impl Drop for Answer {
    fn drop(&mut self) {
        self.0.left.store(true, Ordering::Relaxed);
    }
}

// The sessions

enum Part {
    Text(String),
    Call(Value),
    End(&'static str, Value),
}

static SESSIONS: Mutex<Vec<Arc<Mutex<Session>>>> = Mutex::new(Vec::new());
static KEEPER: Once = Once::new();
static COUNT: AtomicU64 = AtomicU64::new(0);

fn lock<T>(what: &Mutex<T>) -> MutexGuard<'_, T> {
    what.lock().unwrap_or_else(|e| e.into_inner())
}

fn now() -> Duration {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default()
}

fn unique(what: &str) -> String {
    format!("{what}_{:x}_{:x}", now().as_nanos() as u64, COUNT.fetch_add(1, Ordering::Relaxed))
}

/// Sessions are only read while they answer, so between questions someone else has to answer the server's pings.
fn keep_alive() {
    loop {
        thread::sleep(ALIVE);
        let sessions = lock(&SESSIONS).clone();
        for session in sessions {
            if let Ok(mut session) = session.try_lock() {
                if session.used.elapsed() > IDLE {
                    session.leave();
                }
                while let Ok(Some(_)) = session.look(Duration::from_millis(1)) {}
            }
        }
    }
}

fn answer(asked: &Value, key: &str, pipe: &Pipe) -> Result<(), Failed> {
    KEEPER.call_once(|| {
        thread::spawn(keep_alive);
    });
    let (rules, items) = split(&asked["messages"]);
    let mut sessions = lock(&SESSIONS);
    // The free session that holds most of this conversation already.
    let mut best: Option<(usize, Arc<Mutex<Session>>)> = None;
    for session in sessions.iter() {
        let Ok(free) = session.try_lock() else { continue };
        if free.key != key {
            continue;
        }
        let kept = if free.rules == rules { 1 + free.compare(&items, free.held.len()).0.len() } else { 0 };
        if best.as_ref().map_or(true, |(most, _)| kept > *most) {
            best = Some((kept, session.clone()));
        }
    }
    let session = match best {
        Some((kept, session)) if kept > 0 || sessions.len() >= 4 => session,
        _ => {
            let session = Arc::new(Mutex::new(Session::new(key)));
            sessions.push(session.clone());
            session
        }
    };
    let mut session = lock(&session);
    drop(sessions);
    let head = json!({ "id": unique("chatcmpl"), "created": now().as_secs(), "model": asked["model"] });
    let streams = asked["stream"] == true;
    let (mut calls, mut whole) = (Vec::new(), None::<String>);
    let mut begun = false;
    let mut give = |part: Part| {
        if streams && !begun {
            pipe.give(Some(Ok(chunk(&head, json!({ "role": "assistant", "content": "" }), None))));
        }
        begun = true;
        match part {
            Part::Text(text) if streams => pipe.give(Some(Ok(chunk(&head, json!({ "content": text }), None)))),
            Part::Text(text) => whole.get_or_insert_with(String::new).push_str(&text),
            Part::Call(mut call) => {
                if streams {
                    call["index"] = json!(calls.len());
                    pipe.give(Some(Ok(chunk(&head, json!({ "tool_calls": [&call] }), None))));
                }
                calls.push(call);
            }
            Part::End(finish, usage) if streams => {
                pipe.give(Some(Ok(chunk(&head, json!({}), Some(finish)))));
                if asked["stream_options"]["include_usage"] == true {
                    let mut last = head.clone();
                    last["object"] = json!("chat.completion.chunk");
                    last["choices"] = json!([]);
                    last["usage"] = usage;
                    pipe.give(Some(Ok(line(&last.to_string()))));
                }
                pipe.give(Some(Ok(line("[DONE]"))));
            }
            Part::End(finish, usage) => {
                let mut message = json!({ "role": "assistant", "content": whole });
                if !calls.is_empty() {
                    message["tool_calls"] = json!(calls);
                }
                let mut answer = head.clone();
                answer["object"] = json!("chat.completion");
                answer["choices"] = json!([{ "index": 0, "message": message, "finish_reason": finish }]);
                answer["usage"] = usage;
                pipe.give(Some(Ok(answer.to_string().into_bytes())));
            }
        }
    };
    let mut wrote = false;
    let mut again = true;
    loop {
        let done = session.agree(&rules, &items, &asked["tools"], &pipe.left).and_then(|()| {
            session.answer(asked, &pipe.left, &mut |part| {
                wrote = true;
                give(part);
            })
        });
        match done {
            // What it already wrote may have been done, so it must not begin anew.
            Err(failed) if failed.broken && again && !wrote => again = false,
            done => {
                if done.is_err() {
                    session.stop();
                }
                session.used = Instant::now();
                return done;
            }
        }
    }
}

fn line(text: &str) -> Vec<u8> {
    format!("data: {text}\n\n").into_bytes()
}

fn chunk(head: &Value, delta: Value, finish: Option<&str>) -> Vec<u8> {
    let mut chunk = head.clone();
    chunk["object"] = json!("chat.completion.chunk");
    chunk["choices"] = json!([{ "index": 0, "delta": delta, "finish_reason": finish }]);
    line(&chunk.to_string())
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    User,
    Note,
    Assistant,
    Picture,
    Call,
    Result,
}

#[derive(Clone)]
struct Item {
    kind: Kind,
    text: String, // also the address of a picture, or the arguments of a call
    call: String,
    name: String,
    id: String,
    noted: bool, // a call that the session knows only from our words
}

impl Item {
    fn new(kind: Kind, text: impl Into<String>, call: &Value) -> Self {
        let (text, call) = (text.into(), text_of(call));
        Self { kind, text, call, name: String::new(), id: String::new(), noted: false }
    }

    fn same(&self, other: &Self) -> bool {
        let alike = self.kind == other.kind && self.call == other.call;
        alike && (self.kind == Kind::Call || self.text.trim() == other.text.trim())
    }
}

struct Session {
    key: String,
    socket: Option<(WebSocket<MaybeTlsStream<TcpStream>>, TcpStream)>, // the second one only sets how long we wait
    rules: String,
    functions: Option<Value>,
    held: Vec<Item>,
    answering: bool,
    used: Instant,
}

impl Session {
    fn new(key: &str) -> Self {
        let (key, used) = (key.to_owned(), Instant::now());
        Self { key, socket: None, rules: String::new(), functions: None, held: Vec::new(), answering: false, used }
    }

    /// Which items the session can keep, and where the new ones start. New ones can only go to the end.
    fn compare(&self, items: &[Item], end: usize) -> (HashSet<usize>, usize) {
        let (mut kept, mut from, mut at) = (HashSet::new(), 0, 0);
        let mut since = None; // where the agent's shortened texts begin, until something that we hold follows
        while at < items.len() {
            if let Some(found) = (from..end).find(|&i| self.held[i].same(&items[at])) {
                if let Some(since) = since.take() {
                    let short: Vec<&str> = items[since..at].iter().map(|item| item.text.as_str()).collect();
                    let short = short.join("\n");
                    for i in from..found {
                        if matches!(self.held[i].kind, Kind::User | Kind::Note) {
                            if !short.contains(&self.held[i].text) {
                                return self.compare(items, i); // it says something else now
                            }
                            kept.insert(i);
                        }
                    }
                }
                kept.insert(found);
                from = found + 1;
            } else if self.replaces(items, at, from.min(end)..end) {
                since = since.or(Some(at));
            } else {
                break;
            }
            at += 1;
        }
        // A result stays with its call.
        for (i, held) in self.held.iter().enumerate() {
            let with = |j: &usize| self.held[*j].kind == Kind::Call && self.held[*j].call == held.call;
            if held.kind == Kind::Result && kept.iter().any(with) {
                kept.insert(i);
            }
        }
        (kept, since.unwrap_or(at))
    }

    /// Agents shorten what is old: a word in the place of a picture. That is left out if an answer follows that we hold.
    fn replaces(&self, items: &[Item], at: usize, held: std::ops::Range<usize>) -> bool {
        let (item, held) = (&items[at], &self.held[held]);
        let short = match item.kind {
            Kind::Picture | Kind::Call => return false,
            Kind::Result => self.held.iter().any(|old| old.kind == Kind::Result && old.call == item.call),
            _ => {
                let texts = held.iter().filter(|old| old.kind == Kind::User && !old.text.is_empty());
                let words = texts.fold(item.text.clone(), |words, old| words.replacen(&old.text, "", 1));
                words.chars().count() <= NOTE
            }
        };
        let theirs = |old: &Item| matches!(old.kind, Kind::Assistant | Kind::Call | Kind::Result);
        short && items[at + 1..].iter().any(|next| held.iter().any(|old| theirs(old) && old.same(next)))
    }

    fn agree(&mut self, rules: &str, items: &[Item], tools: &Value, left: &AtomicBool) -> Result<(), Failed> {
        if self.socket.is_none() {
            self.open()?;
        }
        while self.answering {
            self.event(left)?;
        }
        let functions = tools.as_array().into_iter().flatten().map(|tool| {
            let mut function = tool["function"].clone();
            function["type"] = json!("function");
            if let Some(function) = function.as_object_mut() {
                function.remove("strict");
            }
            function
        });
        let functions = Some(Value::Array(functions.collect()));
        if self.functions != functions || self.rules != rules {
            let session = json!({
                "type": "realtime", "output_modalities": ["text"], "instructions": rules, "tools": functions,
            });
            self.send("session.update", json!({ "session": session }))?;
            (self.rules, self.functions) = (rules.to_owned(), functions);
        }
        let (kept, new) = self.compare(items, self.held.len());
        let (mut stay, mut gone) = (Vec::new(), Vec::new());
        for (i, item) in std::mem::take(&mut self.held).into_iter().enumerate() {
            if kept.contains(&i) { stay.push(item) } else { gone.push(item) }
        }
        self.held = stay;
        for item in &gone {
            let with_call = gone.iter().any(|other| other.kind == Kind::Call && other.call == item.call);
            if item.kind != Kind::Result || !with_call {
                self.send("conversation.item.delete", json!({ "item_id": item.id }))?;
            }
        }
        items[new..].iter().try_for_each(|item| self.add(item.clone()))
    }

    fn add(&mut self, mut item: Item) -> Result<(), Failed> {
        item.id = unique("chat");
        item.noted = item.kind == Kind::Call;
        let made_here = |old: &Item| old.kind == Kind::Call && !old.noted && old.call == item.call;
        let text = |role: &str, kind: &str, text: &str| {
            let letters: Vec<char> = text.chars().collect();
            let mut pieces: Vec<String> = letters.chunks(LONGEST).map(|piece| piece.iter().collect()).collect();
            if pieces.is_empty() {
                pieces.push(String::new());
            }
            let content: Vec<Value> = pieces.iter().map(|piece| json!({ "type": kind, "text": piece })).collect();
            json!({ "type": "message", "role": role, "content": content })
        };
        let mut sent = match item.kind {
            Kind::Picture => {
                let picture = json!({ "type": "input_image", "image_url": item.text });
                json!({ "type": "message", "role": "user", "content": [picture] })
            }
            Kind::User => text("user", "input_text", &item.text),
            Kind::Assistant => text("assistant", "output_text", &item.text),
            Kind::Note => text("system", "input_text", &item.text),
            Kind::Result if self.held.iter().any(made_here) => {
                let output: String = item.text.chars().take(LONGEST).collect();
                json!({ "type": "function_call_output", "call_id": item.call, "output": output })
            }
            Kind::Result => text("system", "input_text", &format!("The result of your call: {}", item.text)),
            // A session takes no calls that it did not make itself, such as those from before a break.
            Kind::Call => text("system", "input_text", &format!("You called {} with {}", item.name, item.text)),
        };
        sent["id"] = json!(item.id);
        self.held.push(item);
        self.send("conversation.item.create", json!({ "item": sent }))
    }

    fn answer(&mut self, asked: &Value, left: &AtomicBool, give: &mut dyn FnMut(Part)) -> Result<(), Failed> {
        let ask = unique("ask");
        let tools = asked["tools"].as_array().is_some_and(|tools| !tools.is_empty());
        let form = &asked["response_format"]["json_schema"];
        let most = asked["max_completion_tokens"].as_u64().or(asked["max_tokens"].as_u64()).unwrap_or(MOST);
        let mut response = json!({ "tool_choice": "none", "max_output_tokens": most.min(MOST) });
        if tools {
            response["tool_choice"] = match (&asked["tool_choice"], &asked["tool_choice"]["function"]["name"]) {
                (Value::Null, _) => json!("auto"),
                (choice, Value::Null) => choice.clone(),
                (_, name) => json!({ "type": "function", "name": name }),
            };
            if asked["parallel_tool_calls"] == false {
                response["parallel_tool_calls"] = json!(false);
            }
        }
        let formed = !tools && form.is_object();
        if formed {
            // The arguments of a call always fit its form.
            let description = form["description"].as_str().unwrap_or("Gives your answer.");
            let answer = json!({
                "type": "function", "name": "answer", "description": description, "parameters": form["schema"],
            });
            response["tools"] = json!([answer]);
            response["tool_choice"] = json!({ "type": "function", "name": "answer" });
        }
        self.answering = true;
        self.send("response.create", json!({ "response": response, "frame_after": null, "event_id": ask }))?;
        let (mut event, mut trouble, mut calls) = (Value::Null, String::new(), 0);
        while self.answering {
            event = self.event(left)?;
            match event["type"].as_str().unwrap_or_default() {
                "response.output_text.delta" => give(Part::Text(text_of(&event["delta"]))),
                "response.function_call_arguments.done" if formed => {
                    self.held.pop();
                    self.send("conversation.item.delete", json!({ "item_id": event["item_id"] }))?;
                    give(Part::Text(text_of(&event["arguments"])));
                }
                "response.function_call_arguments.done" => {
                    let function = json!({ "name": event["name"], "arguments": event["arguments"] });
                    give(Part::Call(json!({ "id": event["call_id"], "type": "function", "function": function })));
                    calls += 1;
                }
                "error" => {
                    trouble = text_of(&event["error"]["message"]);
                    if event["error"]["event_id"] == ask.as_str() {
                        self.answering = false;
                    }
                }
                _ => {}
            }
        }
        let status = event["response"]["status"].as_str().unwrap_or("failed");
        if matches!(status, "failed" | "cancelled") {
            return Err(Failed::new(format!("The model gave no answer. {trouble}").trim()));
        }
        let finish = match (status, calls) {
            ("incomplete", _) => "length",
            (_, 0) => "stop",
            _ => "tool_calls",
        };
        let used = |what: &str| event["response"]["usage"][what].as_u64().unwrap_or(0);
        let usage = json!({
            "prompt_tokens": used("input_tokens"),
            "completion_tokens": used("output_tokens"),
            "total_tokens": used("total_tokens"),
        });
        give(Part::End(finish, usage));
        Ok(())
    }

    fn open(&mut self) -> Result<(), Failed> {
        self.leave();
        let none = |_| Failed::new("openpersist did not take the connection. Is it running, and is the key right?");
        let mut request = SERVER.into_client_request().map_err(|e| Failed::new(e.to_string()))?;
        if !self.key.is_empty() {
            let key = format!("Bearer {}", self.key).parse();
            request.headers_mut().insert("Authorization", key.map_err(|_| Failed::new("The key is not one."))?);
        }
        let uri = request.uri();
        let host = uri.host().unwrap_or_default().trim_matches(['[', ']']);
        let port = uri.port_u16().unwrap_or(if uri.scheme_str() == Some("wss") { 443 } else { 80 });
        let places = (host, port).to_socket_addrs().map_err(none)?;
        let mut streams = places.filter_map(|place| TcpStream::connect_timeout(&place, ALIVE).ok());
        let stream = streams.next().ok_or_else(|| none(ErrorKind::NotConnected.into()))?;
        let _ = stream.set_nodelay(true);
        let waits = stream.try_clone().map_err(none)?;
        waits.set_read_timeout(Some(SILENCE)).map_err(none)?;
        match tungstenite::client_tls(request, stream) {
            Ok((socket, _)) => self.socket = Some((socket, waits)),
            Err(HandshakeError::Failure(Error::Http(answer))) => {
                let status = answer.status().as_u16();
                let message = format!("openpersist refused the connection ({status}). Are the key and the model right?");
                return Err(Failed { status, message, broken: false });
            }
            Err(error) => return Err(Failed::new(format!("openpersist did not take the connection: {error}"))),
        }
        Ok(())
    }

    /// The next event, or none if there is none so soon.
    fn look(&mut self, wait: Duration) -> Result<Option<Value>, Failed> {
        let Some((socket, waits)) = &mut self.socket else { return Err(Failed::broken()) };
        let _ = waits.set_read_timeout(Some(wait));
        let event: Value = match socket.read() {
            Ok(Message::Text(text)) => serde_json::from_str(text.as_str()).unwrap_or_default(),
            Ok(_) => return Ok(Some(Value::Null)),
            Err(Error::Io(e)) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {
                return Ok(None);
            }
            Err(_) => {
                self.leave();
                return Err(Failed::broken());
            }
        };
        // What the model wrote is in the session too, also when nobody waits for it.
        let wrote = match event["type"].as_str().unwrap_or_default() {
            "response.done" => {
                self.answering = false;
                None
            }
            "response.output_text.done" => Some(Item::new(Kind::Assistant, text_of(&event["text"]), &Value::Null)),
            "response.function_call_arguments.done" => {
                let mut call = Item::new(Kind::Call, text_of(&event["arguments"]), &event["call_id"]);
                call.name = text_of(&event["name"]);
                Some(call)
            }
            _ => None,
        };
        self.held.extend(wrote.map(|item| Item { id: text_of(&event["item_id"]), ..item }));
        Ok(Some(event))
    }

    fn event(&mut self, left: &AtomicBool) -> Result<Value, Failed> {
        let since = Instant::now();
        loop {
            if left.load(Ordering::Relaxed) {
                return Err(Failed::new("Nobody waits for the answer."));
            }
            match self.look(LOOK)? {
                Some(event) => return Ok(event),
                None if since.elapsed() > SILENCE => {
                    self.leave();
                    return Err(Failed::new("The model took too long to answer."));
                }
                None => {}
            }
        }
    }

    fn send(&mut self, kind: &str, mut event: Value) -> Result<(), Failed> {
        event["type"] = json!(kind);
        let Some((socket, _)) = &mut self.socket else { return Err(Failed::broken()) };
        if socket.send(Message::text(event.to_string())).is_err() {
            self.leave();
            return Err(Failed::broken());
        }
        Ok(())
    }

    /// Nobody waits for the rest of the answer. What was written of it goes, before the next question.
    fn stop(&mut self) {
        if self.answering {
            let _ = self.send("response.cancel", json!({}));
        }
    }

    fn leave(&mut self) {
        self.answering = false;
        self.held.clear();
        self.rules.clear();
        self.functions = None;
        if let Some((mut socket, _)) = self.socket.take() {
            let _ = socket.close(None);
            let _ = socket.flush();
        }
    }
}

fn text_of(value: &Value) -> String {
    value.as_str().unwrap_or_default().to_owned()
}

/// The messages as a session keeps them: the rules, then each text, picture, call and result as one item.
fn split(messages: &Value) -> (String, Vec<Item>) {
    let (mut rules, mut items) = (String::new(), Vec::new());
    for message in messages.as_array().into_iter().flatten() {
        let content = &message["content"];
        let parts = content.as_array().map(Vec::as_slice).unwrap_or_default();
        let texts: Vec<&str> = parts.iter().filter_map(|part| part["text"].as_str()).collect();
        let words = content.as_str().map_or_else(|| texts.join("\n"), str::to_owned);
        match message["role"].as_str().unwrap_or_default() {
            "system" | "developer" => {
                if rules.is_empty() && items.is_empty() && words.chars().count() <= LONGEST {
                    rules = words;
                } else {
                    items.push(Item::new(Kind::Note, words, &Value::Null));
                }
            }
            "tool" => items.push(Item::new(Kind::Result, words, &message["tool_call_id"])),
            "assistant" => {
                if !words.is_empty() {
                    items.push(Item::new(Kind::Assistant, words, &Value::Null));
                }
                for call in message["tool_calls"].as_array().into_iter().flatten() {
                    let mut item = Item::new(Kind::Call, text_of(&call["function"]["arguments"]), &call["id"]);
                    item.name = text_of(&call["function"]["name"]);
                    items.push(item);
                }
            }
            _ if content.is_string() => items.push(Item::new(Kind::User, words, &Value::Null)),
            _ => {
                for part in parts {
                    if let Some(url) = part["image_url"]["url"].as_str() {
                        items.push(Item::new(Kind::Picture, url, &Value::Null));
                    } else if let Some(text) = part["text"].as_str().filter(|text| !text.is_empty()) {
                        items.push(Item::new(Kind::User, text, &Value::Null));
                    }
                }
            }
        }
    }
    (rules, items)
}
