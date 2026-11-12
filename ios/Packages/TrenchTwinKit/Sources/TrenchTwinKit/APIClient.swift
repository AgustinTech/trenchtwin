import Foundation

/// An error reported by the server in its `{"error": {"code", "message"}}` shape.
public struct APIError: Error, Sendable, Equatable, LocalizedError {
    public var status: Int
    public var code: String
    public var message: String

    public var errorDescription: String? { message }
}

/// Failures that happen before a server error body can be read.
public enum ClientError: Error, Sendable, Equatable, LocalizedError {
    case notHTTP
    case unexpectedStatus(Int)
    case invalidScanID(String)

    public var errorDescription: String? {
        switch self {
        case .notHTTP: "The server sent a response that is not HTTP."
        case .unexpectedStatus(let code): "The server answered with HTTP \(code)."
        case .invalidScanID: "That scan id is not valid."
        }
    }
}

public struct ServerHealth: Codable, Sendable, Hashable {
    public var status: String
    public var version: String
}

/// JSON coding shared by the client and the tests.
public enum TrenchTwinJSON {
    /// Python's `datetime.isoformat()` writes microseconds and `+00:00`; Foundation's ISO 8601
    /// parser accepts at most millisecond precision, so the fraction is cut to three digits.
    static func parseDate(_ string: String) -> Date? {
        var s = string
        if let dot = s.firstIndex(of: ".") {
            let fractionStart = s.index(after: dot)
            let fractionEnd = s[fractionStart...].firstIndex { !$0.isNumber } ?? s.endIndex
            let digits = s[fractionStart..<fractionEnd]
            let kept = String(digits.prefix(3)).padding(toLength: 3, withPad: "0", startingAt: 0)
            s.replaceSubrange(fractionStart..<fractionEnd, with: kept)
            return try? Date.ISO8601FormatStyle(includingFractionalSeconds: true).parse(s)
        }
        return try? Date.ISO8601FormatStyle().parse(s)
    }

    public static var decoder: JSONDecoder {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .custom { decoder in
            let container = try decoder.singleValueContainer()
            let raw = try container.decode(String.self)
            guard let date = parseDate(raw) else {
                throw DecodingError.dataCorruptedError(
                    in: container, debugDescription: "Unrecognised date \(raw)")
            }
            return date
        }
        return decoder
    }
}

/// Client for the TrenchTwin REST API (docs/api.md).
public struct APIClient: Sendable {
    public let baseURL: URL
    let session: URLSession

    public init(baseURL: URL, session: URLSession = .shared) {
        self.baseURL = baseURL
        self.session = session
    }

    /// Server-side rule (`trenchtwin.api._store`): ten lowercase hex digits.
    public static func isValidScanID(_ id: String) -> Bool {
        id.count == 10 && id.allSatisfy { $0.isHexDigit && !$0.isUppercase }
    }

    func url(_ path: String, query: [URLQueryItem] = []) -> URL {
        var url = baseURL.appending(path: path)
        if !query.isEmpty { url.append(queryItems: query) }
        return url
    }

    func scanPath(_ id: String, _ rest: String = "") throws(ClientError) -> String {
        guard Self.isValidScanID(id) else { throw .invalidScanID(id) }
        return "api/scans/\(id)" + rest
    }

    /// Throws `APIError` (or `ClientError`) unless the response is 2xx.
    static func check(_ data: Data, _ response: URLResponse) throws {
        guard let http = response as? HTTPURLResponse else { throw ClientError.notHTTP }
        guard (200..<300).contains(http.statusCode) else {
            struct Envelope: Decodable {
                struct Body: Decodable {
                    var code: String
                    var message: String
                }
                var error: Body
            }
            if let body = try? JSONDecoder().decode(Envelope.self, from: data) {
                throw APIError(status: http.statusCode, code: body.error.code, message: body.error.message)
            }
            throw ClientError.unexpectedStatus(http.statusCode)
        }
    }

    /// Seconds the health check and the scan list wait for a silent server. On a local network
    /// both answer in well under a second, so an unreachable Mac shows up as offline quickly
    /// instead of after URLSession's default minute.
    static let probeTimeout: TimeInterval = 10

    func get<T: Decodable>(
        _ type: T.Type, _ path: String, query: [URLQueryItem] = [], timeout: TimeInterval? = nil
    ) async throws -> T {
        var request = URLRequest(url: url(path, query: query))
        if let timeout { request.timeoutInterval = timeout }
        let (data, response) = try await session.data(for: request)
        try Self.check(data, response)
        return try TrenchTwinJSON.decoder.decode(T.self, from: data)
    }

    public func health() async throws -> ServerHealth {
        try await get(ServerHealth.self, "api/health", timeout: Self.probeTimeout)
    }

    /// Scan summaries, newest first.
    public func scans() async throws -> [Scan] {
        try await get([Scan].self, "api/scans", timeout: Self.probeTimeout)
    }

    /// Summary plus `analysis` once the scan is done.
    public func scan(id: String) async throws -> Scan {
        try await get(Scan.self, scanPath(id))
    }

    public func section(scanID: String, station: Double) async throws -> SectionSlice {
        try await get(
            SectionSlice.self, scanPath(scanID, "/section"),
            query: [URLQueryItem(name: "station", value: String(station))])
    }

    public func points(scanID: String, maxPoints: Int = 400_000) async throws -> PointBuffer {
        let (data, response) = try await session.data(
            from: url(
                try scanPath(scanID, "/points"),
                query: [URLQueryItem(name: "max_points", value: String(maxPoints))]))
        try Self.check(data, response)
        return try PointBuffer(data: data)
    }

    /// Analyses one of the server's synthetic demo scenes (`POST /api/scans/demo`).
    public func startDemo(scenario: String = "basic", name: String? = nil) async throws -> Scan {
        var request = URLRequest(url: url("api/scans/demo"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let body: [String: Any] = ["scenario": scenario, "name": name ?? NSNull()]
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await session.data(for: request)
        try Self.check(data, response)
        return try TrenchTwinJSON.decoder.decode(Scan.self, from: data)
    }

    public func delete(scanID: String) async throws {
        var request = URLRequest(url: url(try scanPath(scanID)))
        request.httpMethod = "DELETE"
        let (data, response) = try await session.data(for: request)
        try Self.check(data, response)
    }

    /// Uploads a point cloud (`POST /api/scans`). `progress` receives the sent fraction, 0...1.
    ///
    /// `upAxis` and `units` (API fields `up_axis`, `units`) say how the file is written. `nil`
    /// leaves them to the server, which detects them from the geometry and refuses a scan that
    /// does not show them (422 `ambiguous_scan`), so pass them whenever they are known.
    public func upload(
        file: URL,
        name: String?,
        upAxis: String? = nil,
        units: String? = nil,
        progress: @escaping @Sendable (Double) -> Void = { _ in }
    ) async throws -> Scan {
        var form = MultipartForm()
        if let name, !name.isEmpty { form.addField("name", name) }
        if let upAxis { form.addField("up_axis", upAxis) }
        if let units { form.addField("units", units) }
        form.setFile(field: "file", filename: file.lastPathComponent, contentsOf: file)
        let body = FileManager.default.temporaryDirectory
            .appending(path: "upload-\(UUID().uuidString).multipart")
        defer { try? FileManager.default.removeItem(at: body) }
        try form.write(to: body)

        var request = URLRequest(url: url("api/scans"))
        request.httpMethod = "POST"
        request.setValue(form.contentType, forHTTPHeaderField: "Content-Type")
        let (data, response) = try await session.upload(
            for: request, fromFile: body, delegate: UploadProgress(report: progress))
        try Self.check(data, response)
        progress(1)
        return try TrenchTwinJSON.decoder.decode(Scan.self, from: data)
    }

    /// Downloads an export into a temporary folder, named as the server suggests.
    public func download(_ export: ExportKind, scanID: String) async throws -> URL {
        let (temp, response) = try await session.download(
            from: url(try scanPath(scanID, "/exports/\(export.rawValue)")))
        if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            let data = (try? Data(contentsOf: temp)) ?? Data()
            try Self.check(data, response)
        }
        let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let name = response.suggestedFilename ?? export.rawValue
        let destination = folder.appending(path: name)
        try FileManager.default.moveItem(at: temp, to: destination)
        return destination
    }

    /// Polls the scan until it is done or failed, yielding every change of status.
    /// The web viewer polls every 500 ms; so does this by default.
    public func updates(scanID: String, every interval: Duration = .milliseconds(500))
        -> AsyncThrowingStream<Scan, Error>
    {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    var last: Scan?
                    while !Task.isCancelled {
                        let scan = try await self.scan(id: scanID)
                        if scan != last { continuation.yield(scan) }
                        last = scan
                        if scan.isFinished { break }
                        try await Task.sleep(for: interval)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

/// Forwards upload progress from the task delegate to a closure.
final class UploadProgress: NSObject, URLSessionTaskDelegate, Sendable {
    let report: @Sendable (Double) -> Void

    init(report: @escaping @Sendable (Double) -> Void) {
        self.report = report
    }

    func urlSession(
        _ session: URLSession, task: URLSessionTask, didSendBodyData bytesSent: Int64,
        totalBytesSent: Int64, totalBytesExpectedToSend: Int64
    ) {
        guard totalBytesExpectedToSend > 0 else { return }
        report(min(1, Double(totalBytesSent) / Double(totalBytesExpectedToSend)))
    }
}
