// Chat completions over a live session of openpersist. `openpersist connect` puts this file into agents that have no
// live connection of their own.
//
// Such an agent sends the whole conversation with every question. Here a session keeps it: only what is new goes over
// the line, and what the agent has dropped is taken out. The agent sees the same requests and answers as before.
import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

private let server = "<WS>/v1/realtime?model=<MODEL>"
private let longest = 20_000 // letters in one text
private let most = 4096 // tokens in one answer
private let silence = 120.0 // seconds without a word before we give up
private let idle = 300.0 // how long a session is kept for the next question
private let note = 200 // letters: what an agent puts in the place of something old is no longer than this

/// Answers the requests of a `URLSession` that go to `/chat/completions` at our address. All others pass by.
final class OpenpersistChat: URLProtocol {
    private var reply: OpenpersistReply?

    static let session = URLSession(configuration: into(.ephemeral))

    /// For a session of the agent's own, before it is made.
    static func into(_ configuration: URLSessionConfiguration) -> URLSessionConfiguration {
        configuration.protocolClasses = [OpenpersistChat.self] + (configuration.protocolClasses ?? [])
        return configuration
    }

    override class func canInit(with request: URLRequest) -> Bool {
        guard request.httpMethod == "POST", let url = request.url, let ours = URL(string: server) else { return false }
        let local = ["localhost", "127.0.0.1", "::1", "[::1]"]
        let host = url.host == ours.host || (local.contains(url.host ?? "") && local.contains(ours.host ?? ""))
        return host && url.port == ours.port && url.path.hasSuffix("/chat/completions")
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let body = Self.body(of: request)
        let key = request.value(forHTTPHeaderField: "Authorization")?.replacingOccurrences(of: "Bearer ", with: "") ?? ""
        reply = OpenpersistReply(to: self)
        reply?.start(body, key: key)
    }

    override func stopLoading() {
        reply?.stop()
        reply = nil
    }

    private static func body(of request: URLRequest) -> Data {
        if let body = request.httpBody { return body }
        guard let stream = request.httpBodyStream else { return Data() }
        var data = Data(), piece = [UInt8](repeating: 0, count: 65_536)
        stream.open()
        defer { stream.close() }
        while case let count = stream.read(&piece, maxLength: piece.count), count > 0 { data.append(contentsOf: piece[..<count]) }
        return data
    }

    fileprivate static func object(_ data: Data) -> [String: Any] {
        (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
    }
}

/// What the agent's session gets, in the form that it expects.
private final class OpenpersistReply: @unchecked Sendable {
    private let source: OpenpersistChat
    private let lock = NSLock()
    private var stopped = false
    private var work: Task<Void, Never>?

    init(to source: OpenpersistChat) { self.source = source }

    func start(_ body: Data, key: String) { work = Task { await self.answer(body, key: key) } }

    func stop() {
        work?.cancel()
        lock.lock()
        stopped = true
        lock.unlock()
    }

    /// Nothing may reach the agent's session once it has stopped this.
    private func tell(_ what: (URLProtocolClient) -> Void) {
        lock.lock()
        defer { lock.unlock() }
        if !stopped, !Task.isCancelled, let client = source.client { what(client) }
    }

    private func respond(_ status: Int, _ type: String) {
        let headers = ["Content-Type": type]
        let response = HTTPURLResponse(url: source.request.url!, statusCode: status, httpVersion: "HTTP/1.1", headerFields: headers)!
        tell { $0.urlProtocol(source, didReceive: response, cacheStoragePolicy: .notAllowed) }
    }

    private func write(_ object: [String: Any], before: String = "", after: String = "") {
        let json = (try? JSONSerialization.data(withJSONObject: object, options: [.withoutEscapingSlashes])) ?? Data()
        tell { $0.urlProtocol(source, didLoad: Data(before.utf8) + json + Data(after.utf8)) }
    }

    private func answer(_ body: Data, key: String) async {
        let asked = OpenpersistChat.object(body)
        let streams = asked["stream"] as? Bool == true
        let head: [String: Any] = [
            "id": "chatcmpl-\(UUID().uuidString)", "created": Int(Date().timeIntervalSince1970), "model": asked["model"] ?? "",
        ]
        func chunk(_ choices: [[String: Any]], _ more: [String: Any] = [:]) {
            let line = head.merging(["object": "chat.completion.chunk", "choices": choices]) { $1 }.merging(more) { $1 }
            write(line, before: "data: ", after: "\n\n")
        }
        func delta(_ delta: [String: Any], _ reason: Any = NSNull()) {
            chunk([["index": 0, "delta": delta, "finish_reason": reason]])
        }
        var begun = false, text = "", calls: [[String: Any]] = []
        do {
            for try await part in OpenpersistSession.answer(body, key: key) {
                if streams, !begun {
                    respond(200, "text/event-stream")
                    delta(["role": "assistant", "content": ""])
                }
                begun = true
                switch part {
                case .text(let piece):
                    text += piece
                    if streams { delta(["content": piece]) }
                case .call(let id, let name, let arguments):
                    let call: [String: Any] = ["id": id, "type": "function", "function": ["name": name, "arguments": arguments]]
                    if streams { delta(["tool_calls": [call.merging(["index": calls.count]) { $1 }]]) }
                    calls.append(call)
                case .end(let reason, let read, let written):
                    let usage = ["prompt_tokens": read, "completion_tokens": written, "total_tokens": read + written]
                    if streams {
                        delta([:], reason)
                        if (asked["stream_options"] as? [String: Any])?["include_usage"] as? Bool == true { chunk([], ["usage": usage]) }
                        tell { $0.urlProtocol(source, didLoad: Data("data: [DONE]\n\n".utf8)) }
                    } else {
                        var message: [String: Any] = ["role": "assistant", "content": text.isEmpty ? NSNull() : text]
                        if !calls.isEmpty { message["tool_calls"] = calls }
                        respond(200, "application/json")
                        let choice: [String: Any] = ["index": 0, "message": message, "finish_reason": reason]
                        write(head.merging(["object": "chat.completion", "choices": [choice], "usage": usage]) { $1 })
                    }
                }
            }
            tell { $0.urlProtocolDidFinishLoading(source) }
        } catch {
            if Task.isCancelled { return }
            if begun, streams { // too late for a status
                tell { $0.urlProtocol(source, didFailWithError: URLError(.networkConnectionLost)) }
                return
            }
            respond(503, "application/json")
            write(["error": ["message": error.localizedDescription, "type": "server_error"]])
            tell { $0.urlProtocolDidFinishLoading(source) }
        }
    }
}

private enum OpenpersistPart: Sendable {
    case text(String)
    case call(id: String, name: String, arguments: String)
    case end(reason: String, read: Int, written: Int)
}

private struct OpenpersistFailed: LocalizedError {
    var errorDescription: String?
    var broken = false
    init(_ why: String, broken: Bool = false) { (errorDescription, self.broken) = (why, broken) }
}

private enum OpenpersistKind { case user, assistant, picture, call, result, note }

/// A text, a picture, a call or a result, as a session keeps it.
private struct OpenpersistItem {
    var kind: OpenpersistKind
    var text = "" // or the address of a picture, or the arguments of a call
    var call = ""
    var name = ""
    var id = ""
    var noted = false // a call that the session did not make itself, and only knows of

    func same(_ other: OpenpersistItem) -> Bool {
        guard kind == other.kind, call == other.call else { return false }
        func bare(_ text: String) -> String { text.trimmingCharacters(in: .whitespacesAndNewlines) }
        return kind == .call || (kind == .picture ? text == other.text : bare(text) == bare(other.text))
    }
}

@globalActor private actor Openpersist { static let shared = Openpersist() }

@Openpersist private final class OpenpersistSession {
    private static var sessions: [OpenpersistSession] = []

    private let key: String
    private var socket: URLSessionWebSocketTask?
    private var connection = 0
    private var open = false
    private var events: [Data] = []
    private var waiting: CheckedContinuation<Void, Never>?
    private var rules = "", settings = Data(), held: [OpenpersistItem] = []
    private var busy = false, answering = false
    private var used = Date()

    private init(key: String) { self.key = key }

    nonisolated static func answer(_ body: Data, key: String) -> AsyncThrowingStream<OpenpersistPart, Error> {
        AsyncThrowingStream { parts in
            let work = Task { @Openpersist in
                do {
                    try await answer(OpenpersistChat.object(body), key: key) { parts.yield($0) }
                    parts.finish()
                } catch { parts.finish(throwing: error) }
            }
            parts.onTermination = { _ in work.cancel() }
        }
    }

    private static func answer(_ asked: [String: Any], key: String, give: (OpenpersistPart) -> Void) async throws {
        let (rules, items) = split(asked["messages"] as? [[String: Any]] ?? [])
        // The session that knows most of this conversation. An agent may have several, such as one for quick checks.
        var best: (session: OpenpersistSession, kept: Int)?
        for session in sessions where !session.busy && session.key == key {
            let kept = session.rules == rules ? 1 + session.compare(items).kept : 0
            if kept > best?.kept ?? -1 { best = (session, kept) }
        }
        var session = best?.session
        if session == nil || (best?.kept == 0 && sessions.count < 4) {
            session = OpenpersistSession(key: key)
            sessions.append(session!)
        }
        try await session!.run(asked, rules, items, give: give)
    }

    private func run(_ asked: [String: Any], _ rules: String, _ items: [OpenpersistItem], give: (OpenpersistPart) -> Void) async throws {
        busy = true
        defer {
            busy = false
            used = Date()
            let last = used
            Task { [weak self] in
                try? await Task.sleep(nanoseconds: UInt64(idle * 1e9))
                if let self, !self.busy, self.used == last { self.leave() }
            }
        }
        var begun = false
        for again in [true, false] {
            do {
                return try await withTaskCancellationHandler {
                    try await agree(rules, items, asked["tools"] as? [[String: Any]] ?? [])
                    try await answer(asked) { begun = true; give($0) }
                } onCancel: {
                    Task { @Openpersist in self.wake() }
                }
            } catch {
                if answering { // nobody waits for the rest; what was written of it goes before the next question
                    if open { try? await send("response.cancel", [:]) } else { leave() }
                }
                // What it already wrote may have been done, so it must not begin anew then.
                guard let failed = error as? OpenpersistFailed, failed.broken, again, !begun else { throw error }
            }
        }
    }

    /// Which items the session can keep, which have to go, and which are new. New ones can only go to the end.
    private func compare(_ items: [OpenpersistItem], _ limit: Int? = nil) -> (kept: Int, gone: [OpenpersistItem], added: [OpenpersistItem]) {
        let end = limit ?? held.count
        var kept = Set<Int>(), from = 0, at = 0
        var since: Int? // where the agent's shortened texts begin, until something that we hold follows
        while at < items.count {
            if let found = held[from..<end].firstIndex(where: { $0.same(items[at]) }) {
                if let first = since {
                    let short = items[first..<at].map(\.text).joined(separator: "\n")
                    for i in from..<found where [.user, .note].contains(held[i].kind) {
                        if !short.contains(held[i].text) { return compare(items, i) } // it says something else now
                        kept.insert(i)
                    }
                }
                since = nil
                kept.insert(found)
                from = found + 1
            } else if replaces(items, at, held[from..<end]) {
                since = since ?? at
            } else {
                break
            }
            at += 1
        }
        at = since ?? at
        for (i, item) in held.enumerated() where item.kind == .result { // a result stays with its call
            if held.indices.contains(where: { held[$0].kind == .call && held[$0].call == item.call && kept.contains($0) }) { kept.insert(i) }
        }
        return (kept.count, held.indices.filter { !kept.contains($0) }.map { held[$0] }, Array(items[at...]))
    }

    /// Agents shorten what is old: a word in the place of a picture. That is left out if an answer follows that we hold.
    private func replaces(_ items: [OpenpersistItem], _ at: Int, _ held: ArraySlice<OpenpersistItem>) -> Bool {
        let item = items[at]
        if item.kind == .picture || item.kind == .call { return false }
        let words = held.reduce(item.text) { text, old in old.kind == .user ? text.replacingOccurrences(of: old.text, with: "") : text }
        let short = item.kind == .result ? self.held.contains { $0.kind == .result && $0.call == item.call }
            : words.count <= note
        return short && items[(at + 1)...].contains { next in held.contains { [.assistant, .call, .result].contains($0.kind) && $0.same(next) } }
    }

    private func agree(_ rules: String, _ items: [OpenpersistItem], _ tools: [[String: Any]]) async throws {
        try Task.checkCancellation()
        if !open { try await connect() }
        while answering { _ = try await event() }
        let functions = tools.compactMap { tool -> [String: Any]? in
            guard var function = tool["function"] as? [String: Any] else { return nil }
            function["strict"] = nil
            return function.merging(["type": "function"]) { $1 }
        }
        let session: [String: Any] = ["type": "realtime", "output_modalities": ["text"], "instructions": rules, "tools": functions]
        let settings = try JSONSerialization.data(withJSONObject: session, options: [.sortedKeys])
        if settings != self.settings { try await send("session.update", ["session": session]) }
        (self.rules, self.settings) = (rules, settings)
        let (_, gone, added) = compare(items)
        for item in gone where !(item.kind == .result && gone.contains { $0.kind == .call && $0.call == item.call }) {
            try await send("conversation.item.delete", ["item_id": item.id])
        }
        held.removeAll { item in gone.contains { $0.id == item.id } }
        for item in added { try await add(item) }
    }

    private func add(_ new: OpenpersistItem) async throws {
        var item = new
        item.id = "chat_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(20).lowercased()
        func message(_ role: String, _ content: [[String: Any]]) -> [String: Any] {
            ["type": "message", "id": item.id, "role": role, "content": content]
        }
        func pieces(_ text: String, _ type: String = "input_text") -> [[String: Any]] {
            var rest = Substring(text), pieces: [[String: Any]] = []
            repeat {
                pieces.append(["type": type, "text": String(rest.prefix(longest))])
                rest = rest.dropFirst(longest)
            } while !rest.isEmpty
            return pieces
        }
        let sent: [String: Any]
        switch item.kind {
        case .picture: sent = message("user", [["type": "input_image", "image_url": item.text]])
        case .user: sent = message("user", pieces(item.text))
        case .assistant: sent = message("assistant", pieces(item.text, "output_text"))
        case .note: sent = message("system", pieces(item.text))
        case .result where held.contains { $0.kind == .call && !$0.noted && $0.call == item.call }:
            sent = ["type": "function_call_output", "id": item.id, "call_id": item.call, "output": String(item.text.prefix(longest))]
        // A session takes no calls that it did not make itself, such as those from before a break.
        case .call:
            sent = message("system", pieces("You called \(item.name) with \(item.text)"))
            item.noted = true
        case .result: sent = message("system", pieces("The result of your call: \(item.text)"))
        }
        held.append(item)
        try await send("conversation.item.create", ["item": sent])
    }

    private func answer(_ asked: [String: Any], give: (OpenpersistPart) -> Void) async throws {
        let ask = "ask_\(UUID().uuidString)"
        let tools = !(asked["tools"] as? [Any] ?? []).isEmpty
        var choice = asked["tool_choice"] ?? "auto"
        if let name = ((choice as? [String: Any])?["function"] as? [String: Any])?["name"] { choice = ["type": "function", "name": name] }
        let limit = asked["max_completion_tokens"] as? Int ?? asked["max_tokens"] as? Int ?? most
        var response: [String: Any] = ["tool_choice": tools ? choice : "none", "max_output_tokens": min(limit, most)]
        let form = (asked["response_format"] as? [String: Any])?["json_schema"] as? [String: Any]
        let formed = form != nil && !tools
        if formed { // the arguments of a call always fit its form
            response["tools"] = [[
                "type": "function", "name": "answer", "description": form?["description"] ?? "Gives your answer.",
                "parameters": form?["schema"] ?? ["type": "object"],
            ]]
            response["tool_choice"] = ["type": "function", "name": "answer"]
        }
        if asked["parallel_tool_calls"] as? Bool == false { response["parallel_tool_calls"] = false }
        answering = true
        try await send("response.create", ["response": response, "frame_after": NSNull(), "event_id": ask])
        var last: [String: Any] = [:], trouble = "", calls = 0
        while answering {
            last = try await event()
            func field(_ name: String) -> String { last[name] as? String ?? "" }
            switch field("type") {
            case "response.output_text.delta": give(.text(field("delta")))
            case "response.function_call_arguments.done" where formed:
                held.removeLast()
                try await send("conversation.item.delete", ["item_id": field("item_id")])
                give(.text(field("arguments")))
            case "response.function_call_arguments.done":
                calls += 1
                give(.call(id: field("call_id"), name: field("name"), arguments: field("arguments")))
            case "error":
                let error = last["error"] as? [String: Any]
                trouble = error?["message"] as? String ?? ""
                if error?["event_id"] as? String == ask { answering = false }
            default: break
            }
        }
        let done = last["response"] as? [String: Any] ?? [:], usage = done["usage"] as? [String: Any]
        let status = done["status"] as? String ?? "failed"
        if ["failed", "cancelled"].contains(status) { throw OpenpersistFailed("The model gave no answer. \(trouble)") }
        give(.end(reason: status == "incomplete" ? "length" : calls > 0 ? "tool_calls" : "stop",
                  read: usage?["input_tokens"] as? Int ?? 0, written: usage?["output_tokens"] as? Int ?? 0))
    }

    private func connect() async throws {
        (rules, settings, held, events, answering) = ("", Data(), [], [], false)
        connection += 1
        let configuration = URLSessionConfiguration.ephemeral
        configuration.connectionProxyDictionary = server.hasPrefix("ws://") ? [:] : nil // a proxy can't reach this computer
        var request = URLRequest(url: URL(string: server)!)
        if !key.isEmpty { request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
        let socket = URLSession(configuration: configuration).webSocketTask(with: request)
        socket.maximumMessageSize = 64 << 20 // pictures come back
        (self.socket, open) = (socket, true)
        socket.resume()
        let connection = connection
        Task { [weak self] in
            while case .success(let message)? = await Self.next(socket) {
                guard let self, self.connection == connection else { return }
                if case .string(let text) = message { self.events.append(Data(text.utf8)) }
                self.wake()
            }
            guard let self, self.connection == connection else { return }
            self.open = false
            self.wake()
        }
        do { _ = try await event() } catch let error as OpenpersistFailed where error.broken {
            throw OpenpersistFailed("openpersist did not take the connection. Is it running, and is the key right?")
        }
    }

    private static func next(_ socket: URLSessionWebSocketTask) async -> Result<URLSessionWebSocketTask.Message, Error>? {
        do { return .success(try await socket.receive()) } catch { return nil }
    }

    private func event() async throws -> [String: Any] {
        let end = Date().addingTimeInterval(silence)
        while events.isEmpty {
            try Task.checkCancellation()
            guard open else {
                answering = false
                throw OpenpersistFailed("The connection to openpersist broke.", broken: true)
            }
            guard Date() < end else {
                leave()
                throw OpenpersistFailed("The model took too long to answer.")
            }
            let timer = Task {
                try await Task.sleep(nanoseconds: UInt64(silence * 1e9))
                wake()
            }
            await withCheckedContinuation { waiting = $0 }
            timer.cancel()
        }
        try Task.checkCancellation()
        let event = OpenpersistChat.object(events.removeFirst())
        func field(_ name: String) -> String { event[name] as? String ?? "" }
        switch field("type") { // what the model wrote is in the session too, also when nobody waits for it
        case "response.output_text.done": held.append(OpenpersistItem(kind: .assistant, text: field("text"), id: field("item_id")))
        case "response.function_call_arguments.done":
            held.append(OpenpersistItem(kind: .call, text: field("arguments"), call: field("call_id"), name: field("name"), id: field("item_id")))
        case "response.done": answering = false
        default: break
        }
        return event
    }

    private func wake() {
        waiting?.resume()
        waiting = nil
    }

    private func send(_ type: String, _ fields: [String: Any]) async throws {
        let data = try JSONSerialization.data(withJSONObject: fields.merging(["type": type]) { $1 }, options: [.withoutEscapingSlashes])
        do { try await socket?.send(.string(String(decoding: data, as: UTF8.self))) } catch {
            open = false
            throw OpenpersistFailed("The connection to openpersist broke.", broken: true)
        }
    }

    private func leave() {
        (open, answering, held) = (false, false, [])
        connection += 1
        socket?.cancel(with: .normalClosure, reason: nil)
    }

    /// The messages as a session keeps them: the rules, then each text, picture, call and result as one item.
    private static func split(_ messages: [[String: Any]]) -> (rules: String, items: [OpenpersistItem]) {
        var rules = "", items: [OpenpersistItem] = []
        for message in messages {
            let content = message["content"]
            let parts = content as? [[String: Any]] ?? [["type": "text", "text": content as? String ?? ""]]
            let words = parts.compactMap { $0["type"] as? String == "text" ? $0["text"] as? String : nil }.joined(separator: "\n")
            switch message["role"] as? String {
            case "system", "developer":
                if rules.isEmpty, items.isEmpty, words.count <= longest { rules = words } else { items.append(OpenpersistItem(kind: .note, text: words)) }
            case "tool": items.append(OpenpersistItem(kind: .result, text: words, call: message["tool_call_id"] as? String ?? ""))
            case "assistant":
                if !words.isEmpty { items.append(OpenpersistItem(kind: .assistant, text: words)) }
                for call in message["tool_calls"] as? [[String: Any]] ?? [] {
                    let function = call["function"] as? [String: Any]
                    items.append(OpenpersistItem(kind: .call, text: function?["arguments"] as? String ?? "", call: call["id"] as? String ?? "",
                                      name: function?["name"] as? String ?? ""))
                }
            default:
                for part in parts {
                    if let url = (part["image_url"] as? [String: Any])?["url"] as? String {
                        items.append(OpenpersistItem(kind: .picture, text: url))
                    } else if let text = part["text"] as? String, !text.isEmpty {
                        items.append(OpenpersistItem(kind: .user, text: text))
                    }
                }
            }
        }
        return (rules, items)
    }
}
