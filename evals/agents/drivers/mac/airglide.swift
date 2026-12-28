// Airglide's own client, once with its check of the model and then two steps of one task.
struct Reply: Equatable, Encodable, Sendable { var text = "" }
struct ReplyStyle: Codable, Equatable, Sendable {}
/// It measures its calls. That is nothing the server sees.
struct ModelCall {
    let metrics: URLSessionTaskDelegate? = nil
    func received(_ data: Data, response: URLResponse) {}
}
enum Timings {
    static func modelCall(_ request: URLRequest, provider: Provider, model: String) -> ModelCall? { nil }
    static func keyRead(since: ContinuousClock.Instant) {}
    static func instruction(_ letters: Int) {}
}
/// Its option --last-step, off as it is by default.
enum LastStep { static let offered = false, instruction = "" }
protocol KeyStore { func read(account: String) throws -> String; func write(_ key: String, account: String) throws }
struct VaultKeyStore: KeyStore {
    func read(account: String) throws -> String { "" }
    func write(_ key: String, account: String) throws {}
}

extension MacCommand { static let instructions = "" } // for the steps without a screen, which are not run here

let environment = ProcessInfo.processInfo.environment
let http = environment["OPENPERSIST_SERVER"]!.replacingOccurrences(of: "ws://", with: "http://")
let jpeg = try Data(contentsOf: URL(fileURLWithPath: environment["FILES"]! + "/frame.jpg"))
var settings = Settings()
settings.provider = .chat
settings.endpoint = http + "/v1/chat/completions"
settings.model = "test"
settings.allowActions = true
settings.screenContext = true
let client = try Client(settings, key: "none")
print(try await client.probe().message)
let first = try await client.next(prompt: "Press Export", jpeg: jpeg, previous: [], history: [], expectsAction: true)
print(first)
let second = try await client.next(prompt: "Press Export", jpeg: jpeg, previous: [], history: [first], expectsAction: true)
print(second)
print("FINISHED")
