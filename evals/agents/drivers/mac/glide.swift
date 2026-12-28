// Glide's own session for a server with OpenAI's format: two turns of one task, and a third that is stopped.
let environment = ProcessInfo.processInfo.environment
let http = environment["OPENPERSIST_SERVER"]!.replacingOccurrences(of: "ws://", with: "http://")
let jpeg = try Data(contentsOf: URL(fileURLWithPath: environment["FILES"]! + "/frame.jpg"))
let config = HTTPModelConfig(backend: .openAI, baseURL: URL(string: http + "/v1")!, model: "test", apiKey: "none", systemPrompt: "You use a Mac.")
@MainActor func turns() async throws {
    let session = HTTPModelSession(configProvider: { config })
    let (events, out) = AsyncStream.makeStream(of: ClaudeEvent.self)
    session.eventHandler = { out.yield($0) }
    try session.start()
    var arriving = events.makeAsyncIterator()
    for (turn, text) in ["Press Export", "The screen now:", "Read it to me", "Thanks"].enumerated() {
        try session.send(text: text, imageJPEG: turn < 2 ? jpeg : nil, priority: nil)
        while let event = await arriving.next() {
            if turn == 2, case .textDelta = event { session.interrupt() }
            guard case .result(let result) = event else { continue }
            print(turn, result.subtype, result.text?.prefix(80) ?? "")
            if turn != 2, result.isError { exit(1) }
            break
        }
    }
    session.shutdown()
}
try await turns()
print("FINISHED")
