// What a Mac has and Linux does not, as far as the agents' own code needs it here.
@_exported import Foundation
@_exported import FoundationNetworking

public struct OSLogPrivacy: Sendable { public static let `public` = Self(), `private` = Self(), auto = Self() }

public struct LogMessage: ExpressibleByStringInterpolation {
    public struct StringInterpolation: StringInterpolationProtocol {
        public init(literalCapacity: Int, interpolationCount: Int) {}
        public mutating func appendLiteral(_ literal: String) {}
        public mutating func appendInterpolation<T>(_ value: T, privacy: OSLogPrivacy = .auto) {}
    }
    public init(stringLiteral value: String) {}
    public init(stringInterpolation: StringInterpolation) {}
}

public struct Logger: Sendable {
    public init(subsystem: String, category: String) {}
    public func debug(_ message: LogMessage) {}
    public func info(_ message: LogMessage) {}
    public func notice(_ message: LogMessage) {}
    public func log(_ message: LogMessage) {}
    public func warning(_ message: LogMessage) {}
    public func error(_ message: LogMessage) {}
    public func fault(_ message: LogMessage) {}
}

public final class OSAllocatedUnfairLock<State>: @unchecked Sendable {
    private var state: State
    private let lock = NSLock()
    public init(initialState: State) { state = initialState }
    public init(uncheckedState: State) { state = uncheckedState }
    public func withLock<R>(_ body: (inout State) throws -> R) rethrows -> R {
        lock.lock()
        defer { lock.unlock() }
        return try body(&state)
    }
}

extension URLSession {
    /// An answer as it arrives. Linux has only the older way, which this uses with the session's own configuration.
    public struct AsyncBytes: AsyncSequence, Sendable {
        public typealias Element = UInt8
        public let task: URLSessionDataTask
        let pieces: AsyncThrowingStream<Data, Error>
        public struct AsyncIterator: AsyncIteratorProtocol {
            var pieces: AsyncThrowingStream<Data, Error>.AsyncIterator
            var piece = Data(), at = 0
            public mutating func next() async throws -> UInt8? {
                while at == piece.count {
                    guard let more = try await pieces.next() else { return nil }
                    (piece, at) = (Data(more), 0)
                }
                defer { at += 1 }
                return piece[at]
            }
        }
        public func makeAsyncIterator() -> AsyncIterator { AsyncIterator(pieces: pieces.makeAsyncIterator()) }

        public var lines: AsyncThrowingStream<String, Error> {
            AsyncThrowingStream { out in
                let work = Task {
                    var line: [UInt8] = []
                    do {
                        for try await byte in self {
                            if byte != 10 { line.append(byte); continue }
                            if !line.isEmpty { out.yield(String(decoding: line, as: UTF8.self)) }
                            line = []
                        }
                        out.finish()
                    } catch { out.finish(throwing: error) }
                }
                out.onTermination = { _ in work.cancel() }
            }
        }
    }

    public func bytes(for request: URLRequest, delegate: URLSessionTaskDelegate? = nil) async throws -> (AsyncBytes, URLResponse) {
        let arrivals = Arrivals()
        let session = URLSession(configuration: configuration, delegate: arrivals, delegateQueue: nil)
        let task = session.dataTask(with: request)
        let pieces = AsyncThrowingStream<Data, Error> { out in
            arrivals.out = out
            out.onTermination = { _ in task.cancel() }
        }
        let response = try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { arrivals.head = $0; task.resume() }
        } onCancel: { task.cancel() }
        session.finishTasksAndInvalidate()
        return (AsyncBytes(task: task, pieces: pieces), response)
    }
}

private final class Arrivals: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    var head: CheckedContinuation<URLResponse, Error>?
    var out: AsyncThrowingStream<Data, Error>.Continuation!

    func urlSession(_ s: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        head?.resume(returning: response)
        head = nil
        completionHandler(.allow)
    }
    func urlSession(_ s: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) { out.yield(data) }
    func urlSession(_ s: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        head?.resume(throwing: error ?? URLError(.badServerResponse))
        head = nil
        out.finish(throwing: error)
    }
}

extension URLSessionWebSocketTask {
    /// A Mac gives a long message as one, Linux in pieces. Every message here is JSON, so it is whole when it can be read.
    public func receiveWhole(after before: String = "", _ done: @escaping @Sendable (Result<Message, Error>) -> Void) {
        receive { result in
            guard case .success(.string(let piece)) = result else { return done(result) }
            let text = before + piece
            if (try? JSONSerialization.jsonObject(with: Data(text.utf8))) != nil { return done(.success(.string(text))) }
            self.receiveWhole(after: text, done)
        }
    }
}

public final class CGImage: @unchecked Sendable { public init() {} }
public typealias CFAbsoluteTime = Double
public func CFAbsoluteTimeGetCurrent() -> CFAbsoluteTime { Date.timeIntervalSinceReferenceDate }

extension URLRequest.NetworkServiceType { public static var responsiveData: Self { .default } }

public enum TLSVersion { case TLSv12 }

extension URLSessionConfiguration {
    public var tlsMinimumSupportedProtocolVersion: TLSVersion { get { .TLSv12 } set {} }
}

extension URLRequest {
    public var assumesHTTP3Capable: Bool { get { false } set {} }
}

public func CFGetTypeID(_ value: NSNumber) -> Int { value is Bool ? 1 : 0 }
public func CFBooleanGetTypeID() -> Int { 1 }

extension URL { public static var cachesDirectory: URL { FileManager.default.temporaryDirectory } }

public typealias CGWindowID = UInt32
public let kSecRandomDefault = 0, errSecSuccess: Int32 = 0
public func SecRandomCopyBytes(_ from: Int, _ count: Int, _ bytes: UnsafeMutableRawPointer) -> Int32 {
    for i in 0..<count { bytes.storeBytes(of: .random(in: 0...255), toByteOffset: i, as: UInt8.self) }
    return errSecSuccess
}

public let F_SETNOSIGPIPE: Int32 = 73
