// Blueski's own live connection on a Mac: a typed task, then a spoken one.
enum CodexAppServer {}
enum WindowReader { static func jpegData(_ image: CGImage, quality: Double) -> Data? { picture } }
enum KeychainStore { static func load(account: String) -> String? { nil } }
enum LocalBrain { static let available = false }
enum CLILocator {
    static func binary(for backend: Backend) -> String? { nil }
    static func defaultModel(for backend: Backend) -> String { "gpt-4.1-mini" }
    static func presetModels(for backend: Backend) -> [String] { [] }
    static func listCLIModels(for backend: Backend) async throws -> [String] { [] }
}
final class RealtimeAudio: Sendable {
    static let shared = RealtimeAudio()
    func flushPlayback() {}
    func stopAll() {}
    func isAgentSpeaking() -> Bool { false }
}
@MainActor final class RealtimeWebRTCClient {
    static let shared = RealtimeWebRTCClient()
    func connect(config: ModelConfig, tools: [[String: Any]], voiceEnabled: Bool, onEvent: @escaping ([String: Any]) -> Void,
                 onError: @escaping (String) -> Void) async throws { fatalError("not this way") }
    func disconnect() {}
    func sendJSON(_ object: [String: Any]) {}
    func pushAudioPCM16(base64: String) {}
    func pushScreenFrame(_ image: CGImage) {}
}

let files = ProcessInfo.processInfo.environment["FILES"]!
let picture = try Data(contentsOf: URL(fileURLWithPath: files + "/frame.jpg"))
let speech = try Data(contentsOf: URL(fileURLWithPath: files + "/speech24.pcm"))
let config = ModelConfig(backend: .openAI, secret: "key")
print("live:", config.usesOpenAIRealtime, "models:", try await config.list())

@Sendable func act(_ steps: [Decision], _ note: String, _ last: Bool) async -> CodexAppServer.ToolOutcome {
    print("does", steps.map(\.signature))
    return .init(success: true, text: "ok", image: CGImage())
}
@Sendable func file(_ request: CodexAppServer.FilesToolRequest) async -> CodexAppServer.ToolOutcome { .init(success: false, text: "", image: nil) }
@Sendable func look(_ reason: String) async -> CodexAppServer.ToolOutcome { .init(success: false, text: "", image: nil) }

print("--- typed")
let typed = try await GeminiLiveClient.shared.runTurn(
    config: config, prompt: "Press Export", image: CGImage(), onDelta: { _ in }, onDesktopCall: act, onFilesCall: file, onCameraCall: look)
print(typed)

print("--- spoken")
let (said, answers) = AsyncStream<String>.makeStream()
let mode = try await GeminiLiveClient.shared.startLiveAudioSession(
    config: config, onAudio: { _ in }, onInputTranscript: { print("heard:", $0) }, onOutputDelta: { answers.yield($0) },
    onInterrupted: { print("speaking") }, onError: { print("error:", $0); answers.finish() }, onDesktopCall: act, onFilesCall: file,
    onCameraCall: look)
GeminiLiveClient.shared.sendLiveVideoFrame(mode: mode, image: CGImage())
for start in stride(from: 0, to: speech.count, by: 4800) {
    let part = speech[start..<min(start + 4800, speech.count)]
    GeminiLiveClient.shared.sendLiveAudioChunk(mode: mode, base64PCM: part.base64EncodedString())
    try await Task.sleep(nanoseconds: 40_000_000)
}
for await text in said where text.hasSuffix(".") {
    print(text)
    print("FINISHED")
    break
}
GeminiLiveClient.shared.stopLiveAudioSession()
fflush(stdout)
_exit(0) // its connection stays open, and an ordinary end crashes on Linux then
