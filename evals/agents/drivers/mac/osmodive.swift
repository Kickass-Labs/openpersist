// OsmoDive's own session for a server with OpenAI's format: two turns of one request.
let environment = ProcessInfo.processInfo.environment
let http = environment["OPENPERSIST_SERVER"]!.replacingOccurrences(of: "ws://", with: "http://")
let jpeg = try Data(contentsOf: URL(fileURLWithPath: environment["FILES"]! + "/frame.jpg"))
let session = ServerSession(URL(string: http + "/v1")!, model: "test", key: "none", local: false)
let picture = Glimpse(jpeg: jpeg, width: 1280, height: 800, area: CGRect(x: 0, y: 0, width: 1280, height: 800), whole: true)
for turn in ["App: Notes\nTargets:\n1 button \"Export\"\nRequest: press Export", "App: Notes\nDone so far: click 1\nRequest: press Export"] {
    for try await line in session.lines(for: turn, picture: picture) { print(line, Step.parse(line) as Any) }
}
print("FINISHED")
