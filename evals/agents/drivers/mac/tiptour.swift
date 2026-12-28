// TipTour's own live voice client: a request in words, which is what its speech model on the Mac makes, and a spoken one.
enum JevRoute { case typeSafe
    var modelID: String { "" }
    var keyName: String { "" }
    var keyPageURL: URL? { nil }
}
let environment = ProcessInfo.processInfo.environment
let files = URL(fileURLWithPath: environment["FILES"]!)
let jpeg = try Data(contentsOf: files.appendingPathComponent("frame.jpg"))
let speech = try Data(contentsOf: files.appendingPathComponent("speech24.pcm"))
let live = LiveVoiceClient(provider: .openAI)
var turns = 0
live.onEvent = { event in
    print(event)
    switch event {
    case .toolCall(let id, let name, _): live.sendToolResponse(id: id, name: name, response: ["ok": true])
    case .turnComplete: turns += 1
    case .error, .unexpectedDisconnect: exit(1)
    default: break
    }
}
@MainActor func turn(_ number: Int) async throws {
    for _ in 0..<1500 where turns < number { try await Task.sleep(nanoseconds: 10_000_000) }
    if turns < number { print("nothing came"); exit(1) }
}
try await live.connect(apiKey: "key", systemPrompt: "You use a Mac.")
print("--- typed")
await live.sendScreenshot(jpeg)
try await live.sendUtterance("Press the export button")
try await turn(1)
print("--- spoken")
for start in stride(from: 0, to: speech.count, by: 4800) {
    try await live.sendAudioChunk(speech.subdata(in: start..<min(start + 4800, speech.count)))
    try await Task.sleep(nanoseconds: 40_000_000)
}
try await turn(2)
live.disconnect()
print("FINISHED")
