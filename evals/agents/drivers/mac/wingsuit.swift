// Wingsuit's own requests to its model: three steps of one task, each with the whole conversation so far.
func envValue(_ name: String) -> String? { ProcessInfo.processInfo.environment[name] }
func askClaude(system: String, user: String, maxTokens: Int) async -> String? { nil }

let files = URL(fileURLWithPath: ProcessInfo.processInfo.environment["FILES"]!)
let screen: [String: Any] = ["type": "image", "source": ["type": "base64", "media_type": "image/jpeg",
    "data": try Data(contentsOf: files.appendingPathComponent("frame.jpg")).base64EncodedString()]]
let tools: [[String: Any]] = [["type": "computer_toolset"]]
var talk: [[String: Any]] = [["role": "user", "content": [["type": "text", "text": "Press Export"], screen]]]

setenv("WINGSUIT_PROVIDER", "custom", 1)
setenv("WINGSUIT_BASE_URL", ProcessInfo.processInfo.environment["OPENPERSIST_SERVER"]!.replacingOccurrences(of: "ws", with: "http") + "/v1", 1)
setenv("WINGSUIT_MODEL", "test", 1)
for step in 1...3 {
    let answer = try await LLM.complete(["max_tokens": 500, "system": "You use a Mac.", "messages": talk, "tools": tools])
    let content = answer["content"] as! [[String: Any]]
    talk.append(["role": "assistant", "content": content])
    print(step, content.map { "\($0["name"] ?? $0["text"] ?? "") \($0["input"] ?? "")" })
    guard let call = content.first(where: { $0["type"] as? String == "tool_use" }) else { break }
    talk.append(["role": "user", "content": [["type": "tool_result", "tool_use_id": call["id"]!, "content": [screen]]]])
}
print("FINISHED")
