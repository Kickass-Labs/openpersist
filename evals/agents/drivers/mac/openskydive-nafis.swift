// OpenSkydive's own planner: two steps of one task, each a request of its own whose answer has a fixed form.
struct SystemLanguageModel { static let `default` = Self(); var isAvailable: Bool { false } }
struct LanguageModelSession {
    struct Options { enum Sampling { case greedy }; init(sampling: Sampling, maximumResponseTokens: Int) {} }
    init(instructions: String) {}
    func respond<T>(to: String, generating: T.Type, options: Options) async throws -> (content: T, Never?) { fatalError() }
}
enum ModelProcess {
    static let qwen = Self.none
    case none
    func request(_ body: [String: Any]) async throws -> Data { fatalError() }
}
struct Chord { init(_ text: String) throws {} }
enum Safety { static func validateApp(_ name: String) throws {} }
extension ControlRole { static func labels(for scene: Scene) -> [Target] { scene.targets } }

let environment = ProcessInfo.processInfo.environment
let http = environment["OPENPERSIST_SERVER"]!.replacingOccurrences(of: "ws://", with: "http://")
let jpeg = try Data(contentsOf: URL(fileURLWithPath: environment["FILES"]! + "/frame.jpg"))
let button = Target(id: 1, label: "Export", bounds: CGRect(x: 460, y: 480, width: 140, height: 52))
let scene = Scene(app: "Notes", bundle: "notes", pid: 1, bounds: CGRect(x: 0, y: 0, width: 1280, height: 800), targets: [button], jpeg: jpeg)
let options = Options(engine: .trustedRouter, model: "test", apiKey: "none", mode: .assist)
var completed: [String] = []
for _ in 1...2 {
    let step = try await Planner().next(Request(goal: "Press Export", history: [], scene: scene, options: options, completed: completed))
    print(step)
    completed.append("\(step.action) \(step.text)")
}
print("FINISHED")
