// Mindsurf's own client for a model with an address: two steps of one task, streamed, then one asked in one piece.
enum PrivacyRedactor { static func redactText(_ text: String) -> String { text } }

/// Another model, on the Mac itself, that is off here.
enum HoloMode { static let on = false }
enum HoloTarget { static let planningRule = "", linePlanningRule = "" }

/// Mends calls that a model wrote wrongly. The scripted ones are right.
enum ToolCallRepair {
    typealias Repaired = (data: Data, repairs: [String])
    static func repairedActionData(_ data: Data) -> Repaired? { nil }
    static func repairedPlanData(_ data: Data) -> Repaired? { nil }
    static func correctedStep(_ step: ActionStep) -> ActionStep? { nil }
    static func lacksTopLevelPlanFields(_ data: Data) -> Bool { false }
    static func isSaying(_ step: ActionStep) -> Bool { false }
    static func correctingOps(in plan: ModelPlanResponse) -> (plan: ModelPlanResponse, repairs: [String]) { (plan, []) }
    static func withWhatItSays(_ plan: ModelPlanResponse) -> ModelPlanResponse { plan }
    static func dedupe(_ repairs: [String]) -> [String] { repairs }
}

let environment = ProcessInfo.processInfo.environment
let http = environment["OPENPERSIST_SERVER"]!.replacingOccurrences(of: "ws://", with: "http://")
let jpeg = try Data(contentsOf: URL(fileURLWithPath: environment["FILES"]! + "/frame.jpg"))
var messages = [ConversationMessage(role: .user, text: "Press Export", imageJPEG: jpeg, imageWidth: 1280, imageHeight: 800)]
func payload() -> LLMRequestPayload {
    LLMRequestPayload(systemPrompt: "You use a Mac.", messages: messages, tier: .vision, modelID: "test", apiKey: "none", customBaseURL: http + "/v1")
}
for step in 1...2 {
    let answer = try await CustomOpenAIClient.shared.executePlanStreaming(payload(), onActionReady: { print("ready:", $0.op) }, onSayDelta: { print("said:", $0) })
    print(step, answer.plan.say ?? "", answer.plan.actions.map(\.op), answer.plan.done)
    messages[messages.count - 1].imageJPEG = nil
    messages += [ConversationMessage(role: .assistant, text: answer.plan.say ?? "Clicked."),
                 ConversationMessage(role: .user, text: "The screen now:", imageJPEG: jpeg, imageWidth: 1280, imageHeight: 800)]
}
let last = try await CustomOpenAIClient.shared.executePlan(payload())
print(last.plan.say ?? "", last.plan.done)
print("FINISHED")
