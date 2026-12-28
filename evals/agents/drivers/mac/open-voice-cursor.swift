// Open Voice Cursor's own requests to a local model: a task with two steps, each with the newest screen.
enum ImageEncoder {
    static func base64JPEG(_ frame: Frame) throws -> String { "" }
}
enum LiveSocket { static let maxPictures = 5 }
public struct OriginalBuffer: Sendable {}
public struct FrameDetail { let region: CGRect, dataURL: String }
final class LiveRunLog: Sendable { func write(_ event: String, _ fields: [String: Any] = [:]) { print(event) } }

let environment = ProcessInfo.processInfo.environment
let http = environment["OPENPERSIST_SERVER"]!.replacingOccurrences(of: "ws://", with: "http://")
let jpeg = try Data(contentsOf: URL(fileURLWithPath: environment["FILES"]! + "/frame.jpg"))
var options = LiveOptions(model: "test")
options.provider = .local(port: URL(string: http)!.port!)
let size = CGSize(width: 1280, height: 800)
let geometry = LiveGeometry(display: CGRect(origin: .zero, size: size), pixels: size)
var history: [[String: Any]] = [["role": "user", "content": "Press Export"]]
for step in 1...2 {
    let frame = LiveFrame(id: step, jpeg: jpeg, geometry: geometry, capturedAt: nowMs())
    let request = try LiveAPI.chatRequest(options: options, body: LiveAPI.chatBody(options: options, history: history, frame: frame))
    var lines: [String] = []
    try await LiveAPI.readChat(request, log: LiveRunLog(), onFirst: {}, onLine: { lines.append($0) })
    print(step, lines)
    history += [["role": "assistant", "content": lines.joined(separator: "\n")], ["role": "user", "content": "Done."]]
}
print("FINISHED")
