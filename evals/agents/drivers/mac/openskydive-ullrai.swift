// OpenSkydive's own request: one step, then a second one with what was done.
let environment = ProcessInfo.processInfo.environment
let http = environment["OPENPERSIST_SERVER"]!.replacingOccurrences(of: "ws://", with: "http://")
let jpeg = try Data(contentsOf: URL(fileURLWithPath: environment["FILES"]! + "/frame.jpg"))
let model = OpenRouter(key: "none", model: OpenRouter.presets[0].id)
for context in ["App: Notes", "App: Notes. Done: pressed Export"] {
    let result = try await model.ask("Press Export", image: jpeg, context: context)
    print(result.plan.kind, result.plan.reply)
}
print("FINISHED")
