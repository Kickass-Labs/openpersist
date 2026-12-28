// Cloudglide's own provider for OpenAI's format: two steps of one task.
public enum APIKeyKeychainStore {
    static func load(account: String) -> String? { nil }
    public static func resolveOpenAIKey() -> String? { "none" }
}
let environment = ProcessInfo.processInfo.environment
let http = environment["OPENPERSIST_SERVER"]!.replacingOccurrences(of: "ws://", with: "http://")
let jpeg = try Data(contentsOf: URL(fileURLWithPath: environment["FILES"]! + "/frame.jpg"))
let provider = OpenAICompatibleProvider(baseURL: URL(string: http + "/v1")!)
let display = DisplayDescriptor(displayID: 1, cgBounds: Rect2D(x: 0, y: 0, width: 1280, height: 800), scaleFactor: 1, isPrimary: true)
for step in 0...1 {
    let frame = ScreenFrame(sequence: UInt64(step), monotonicMs: 0, display: display, imageWidth: 1280, imageHeight: 800,
                            jpegData: jpeg, perceptualHash: 0, frontmostApp: "Notes")
    let decision = try await provider.decide(context: TurnContext(
        turnID: "1", taskID: 1, taskTitle: "Export", userInstruction: "Press Export", frame: frame, recentHistory: [],
        memoryContext: "", previousOutcomes: [], stepIndex: step, maxSteps: 4, displayChangedSinceLastStep: step > 0))
    print(step, decision.actions.map(\.kind), decision.spokenReply, decision.done)
}
print("FINISHED")
