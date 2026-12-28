// OpenSkydive's own live connection: a typed request, a spoken one, and an answer that is stopped.
func L(_ text: String) -> String { text }
let environment = ProcessInfo.processInfo.environment
let files = URL(fileURLWithPath: environment["FILES"]!)
let jpeg = try Data(contentsOf: files.appendingPathComponent("frame.jpg"))
let speech = try Data(contentsOf: files.appendingPathComponent("speech24.pcm"))
let socket = try RealtimeSocket(endpoint: environment["OPENPERSIST_SERVER"]! + "/v1/realtime", model: "test", bearer: "key")
var events: [RealtimeEvent] = []
try socket.open(onEvent: { events.append($0) }, onFailure: { print("failed:", $0); exit(1) })

@MainActor func next(_ wanted: (RealtimeEvent) -> Bool) async throws -> RealtimeEvent {
    for _ in 0..<1500 {
        while !events.isEmpty {
            let event = events.removeFirst()
            if event != .ignored { print(event) }
            if wanted(event) { return event }
        }
        try await Task.sleep(nanoseconds: 10_000_000)
    }
    print("nothing came"); exit(1)
}
func done(_ event: RealtimeEvent) -> Bool { if case .done = event { true } else { false } }

try socket.send(RealtimeWire.configure())
_ = try await next { $0 == .ready }
print("--- typed")
try socket.sendFrame(RealtimeWire.image(jpeg))
try socket.send(RealtimeWire.text("Press the export button"))
try socket.send(RealtimeWire.respond("one"))
_ = try await next(done)
print("--- spoken")
for start in stride(from: 0, to: speech.count, by: 4800) {
    try socket.send(RealtimeWire.audio(speech.subdata(in: start..<min(start + 4800, speech.count))))
    try await Task.sleep(nanoseconds: 40_000_000)
}
_ = try await next { if case .speechCommitted = $0 { true } else { false } }
try socket.send(RealtimeWire.respond("two"))
_ = try await next(done)
print("--- stopped")
try socket.send(RealtimeWire.text("Tell me a story"))
try socket.send(RealtimeWire.respond("three"))
if case .delta(let id, _) = try await next({ if case .delta = $0 { true } else { false } }) {
    try socket.send(RealtimeWire.cancel(id))
}
try socket.send(RealtimeWire.text("Thanks"))
try socket.send(RealtimeWire.respond("four"))
_ = try await next { if case .done(_, let text) = $0 { text.contains("Bye.") } else { false } }
socket.close()
print("FINISHED")
