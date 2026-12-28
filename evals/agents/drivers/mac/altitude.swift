// Altitude's own client: two steps of one task, an answer that is stopped, and a question after it.
enum Keychain { static func get(_ id: String) -> String? { "none" } }
enum CLIModel {
    static func stream(_ config: ProviderConfig, _ messages: [ChatMessage], onDelta: (String) -> Void) async throws -> (String, Usage) { fatalError() }
}
let environment = ProcessInfo.processInfo.environment
let http = environment["OPENPERSIST_SERVER"]!.replacingOccurrences(of: "ws://", with: "http://")
let jpeg = try Data(contentsOf: URL(fileURLWithPath: environment["FILES"]! + "/frame.jpg"))
let client = ChatClient(ProviderConfig(id: "openai", name: "OpenAI", kind: .openai, baseURL: http + "/v1", model: "test"))
var messages = [ChatMessage(.system, "You use a Mac."), ChatMessage(.user, "Press Export", jpeg: jpeg)]
let first = try await client.stream(messages) { print("said:", $0) }.0
messages[1].jpeg = nil
messages += [ChatMessage(.assistant, first), ChatMessage(.user, "The screen now:", jpeg: jpeg)]
print(try await client.stream(messages) { print("said:", $0) }.0)
let asked = messages
let long = Task { try await client.stream(asked + [ChatMessage(.user, "Tell me a story")]) { print("said:", $0) }.0 }
try await Task.sleep(nanoseconds: 1_000_000_000)
long.cancel()
print("stopped:", (try? await long.value) ?? "nothing")
print(try await client.stream(asked + [ChatMessage(.user, "Thanks")]) { _ in }.0)
print("FINISHED")
