// Open Voice Cursor's own way to a server of the user: it finds the server, then does a task with two steps, each with the
// newest screen.
struct VisionMarker { // the picture of its check, which needs a Mac
    static let task = "", width = 0, height = 0
    let width = 0, height = 0
    static func random() -> VisionMarker { VisionMarker() }
    func jpeg() throws -> Data { Data() }
    func accepts(_ point: CGPoint) -> Bool { false }
}

let environment = ProcessInfo.processInfo.environment
let http = environment["OPENPERSIST_SERVER"]!.replacingOccurrences(of: "ws://", with: "http://")
let jpeg = try Data(contentsOf: URL(fileURLWithPath: environment["FILES"]! + "/frame.jpg"))
let found = try await ServiceDirectory().find(http + "/v1", name: "openpersist", key: "key", wire: nil)
let service = ModelService.find("own", in: ["own": found.settings])!
print(service.wire, found.models.map(\.id))
let client = try ServiceClient(config: ProviderConfig(model: found.models[0].id, apiKey: "key", effort: .automatic, service: service))
var turns: [ModelTurn] = []
for step in 1...2 {
    let asked = step == 1 ? "Press Export" : "Done."
    var lines = ""
    turns.append(ModelTurn(parts: [.text(asked), .picture(jpeg, isFine: true)]))
    for try await event in client.stream(instructions: "You use a Mac.", turns: turns).events {
        if case .delta(let text) = event { lines += text }
        if case .counted(let usage) = event { print(usage) }
    }
    print(step, lines)
    turns.append(ModelTurn(role: .assistant, parts: [.text(lines)]))
}
print("FINISHED")
