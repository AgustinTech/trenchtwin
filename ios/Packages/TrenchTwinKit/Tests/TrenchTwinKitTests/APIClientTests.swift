import Foundation
import Testing

@testable import TrenchTwinKit

/// Serves canned responses to a URLSession and records the requests it received.
/// Only the transport is replaced; the client's request building and parsing run for real.
final class StubTransport: URLProtocol, @unchecked Sendable {
    typealias Handler = @Sendable (URLRequest, Data?) -> (Int, Data)
    nonisolated(unsafe) static var handler: Handler = { _, _ in (500, Data()) }
    nonisolated(unsafe) static var requests: [(URLRequest, Data?)] = []
    static let lock = NSLock()

    static func session(_ handler: @escaping Handler) -> URLSession {
        lock.withLock {
            self.handler = handler
            requests = []
        }
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [StubTransport.self]
        return URLSession(configuration: config)
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        var body = request.httpBody
        if body == nil, let stream = request.httpBodyStream {
            stream.open()
            var data = Data()
            var chunk = [UInt8](repeating: 0, count: 64 * 1024)
            while stream.hasBytesAvailable {
                let n = stream.read(&chunk, maxLength: chunk.count)
                if n <= 0 { break }
                data.append(chunk, count: n)
            }
            stream.close()
            body = data
        }
        let (status, data) = Self.lock.withLock {
            Self.requests.append((request, body))
            return Self.handler(request, body)
        }
        let response = HTTPURLResponse(
            url: request.url!, statusCode: status, httpVersion: "HTTP/1.1",
            headerFields: ["Content-Type": "application/json"])!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: data)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

func summaryJSON(id: String = "0123456789", status: String, qa: String = "null") -> Data {
    Data(
        """
        {"id":"\(id)","name":"t","filename":"t.ply","created_at":"2026-11-11T22:33:12.123456+00:00",
         "status":"\(status)","error":null,"n_points":3,"crs":null,"qa_status":\(qa),"metrics":null}
        """.utf8)
}

// Serialized: the stub's handler is process-wide.
@Suite("API client", .serialized)
struct APIClientTests {
    let base = URL(string: "http://192.168.1.20:8000")!

    @Test func serverErrorsSurfaceTheirMessage() async throws {
        let session = StubTransport.session { _, _ in
            (404, Data(#"{"error":{"code":"scan_not_found","message":"Scan 0123456789 does not exist."}}"#.utf8))
        }
        let client = APIClient(baseURL: base, session: session)
        let error = await #expect(throws: APIError.self) { try await client.scan(id: "0123456789") }
        #expect(error?.code == "scan_not_found")
        #expect(error?.localizedDescription == "Scan 0123456789 does not exist.")
        #expect(StubTransport.requests.first?.0.url?.path == "/api/scans/0123456789")
    }

    @Test func nonJSONErrorsKeepTheStatus() async {
        let session = StubTransport.session { _, _ in (502, Data("<html>bad gateway</html>".utf8)) }
        let client = APIClient(baseURL: base, session: session)
        await #expect(throws: ClientError.unexpectedStatus(502)) { try await client.scans() }
    }

    @Test func invalidIDsNeverReachTheNetwork() async {
        let session = StubTransport.session { _, _ in (200, Data()) }
        let client = APIClient(baseURL: base, session: session)
        await #expect(throws: ClientError.invalidScanID("../etc")) { try await client.scan(id: "../etc") }
        #expect(StubTransport.requests.isEmpty)
    }

    @Test(arguments: [("0123456789", true), ("abcdef0123", true), ("ABCDEF0123", false), ("012345678", false)])
    func scanIDRule(id: String, valid: Bool) {
        #expect(APIClient.isValidScanID(id) == valid)
    }

    /// An unreachable server must not leave the scan list blank for URLSession's default minute.
    @Test func healthAndListGiveUpSoonerThanOtherRequests() async throws {
        let session = StubTransport.session { request, _ in
            switch request.url?.path {
            case "/api/health": (200, Data(#"{"status":"ok","version":"1"}"#.utf8))
            case "/api/scans": (200, Data("[]".utf8))
            default: (200, summaryJSON(status: "done"))
            }
        }
        let client = APIClient(baseURL: base, session: session)
        _ = try await client.health()
        _ = try await client.scans()
        _ = try await client.scan(id: "0123456789")
        let timeouts = StubTransport.requests.map(\.0.timeoutInterval)
        #expect(timeouts.count == 3)
        #expect(timeouts[0] <= 15 && timeouts[1] <= 15)
        // Analyses and exports can take the server a while: they keep the session's default.
        #expect(timeouts[2] == 60)
    }

    @Test func sectionSendsTheStation() async throws {
        let session = StubTransport.session { _, _ in
            (
                200,
                Data(
                    #"{"station":2.5,"points":[[0.1,-1.0]],"ground_z":0,"floor_z":-1.2,"top_width":0.8,"bottom_width":0.7,"depth":1.2,"utilities":[{"id":"U1","offset":0.1,"z":-1.0,"radius":0.05}]}"#
                        .utf8)
            )
        }
        let slice = try await APIClient(baseURL: base, session: session).section(
            scanID: "0123456789", station: 2.5)
        #expect(slice.utilities.map(\.id) == ["U1"])
        let url = try #require(StubTransport.requests.first?.0.url)
        #expect(url.path == "/api/scans/0123456789/section")
        #expect(url.query == "station=2.5")
    }

    @Test func uploadSendsMultipartWithNameAndFile() async throws {
        let cloud = FileManager.default.temporaryDirectory.appending(path: "cloud-\(UUID()).ply")
        try PLYWriter.write(points: [SIMD3(1, 2, 3)], to: cloud)
        defer { try? FileManager.default.removeItem(at: cloud) }

        let session = StubTransport.session { _, _ in (202, summaryJSON(status: "processing")) }
        let scan = try await APIClient(baseURL: base, session: session).upload(file: cloud, name: "Trench A")
        #expect(scan.status == .processing)

        let (request, body) = try #require(StubTransport.requests.first)
        #expect(request.httpMethod == "POST")
        #expect(request.url?.path == "/api/scans")
        let contentType = try #require(request.value(forHTTPHeaderField: "Content-Type"))
        #expect(contentType.hasPrefix("multipart/form-data; boundary="))
        let text = String(decoding: try #require(body), as: UTF8.self)
        #expect(text.contains("name=\"name\"\r\n\r\nTrench A\r\n"))
        #expect(text.contains("name=\"file\"; filename=\"\(cloud.lastPathComponent)\""))
        #expect(text.contains("format binary_little_endian 1.0"))
        let boundary = contentType.replacingOccurrences(of: "multipart/form-data; boundary=", with: "")
        #expect(text.hasSuffix("--\(boundary)--\r\n"))
        // Nothing said about the frame: the server detects it (imported files).
        #expect(!text.contains("name=\"up_axis\""))
        #expect(!text.contains("name=\"units\""))
    }

    @Test func uploadOfACaptureNamesItsFrame() async throws {
        let cloud = FileManager.default.temporaryDirectory.appending(path: "cloud-\(UUID()).ply")
        try PLYWriter.write(points: [SIMD3(1, 2, 3)], to: cloud)
        defer { try? FileManager.default.removeItem(at: cloud) }

        let session = StubTransport.session { _, _ in (202, summaryJSON(status: "processing")) }
        _ = try await APIClient(baseURL: base, session: session).upload(
            file: cloud, name: "Trench A", upAxis: PLYWriter.upAxis, units: PLYWriter.units)

        let (_, body) = try #require(StubTransport.requests.first)
        let text = String(decoding: try #require(body), as: UTF8.self)
        #expect(text.contains("name=\"up_axis\"\r\n\r\nz\r\n"))
        #expect(text.contains("name=\"units\"\r\n\r\nm\r\n"))
    }

    @Test func updatesStopWhenTheScanFinishes() async throws {
        let calls = Counter()
        let session = StubTransport.session { _, _ in
            let n = calls.next()
            return (200, summaryJSON(status: n < 3 ? "processing" : "done", qa: n < 3 ? "null" : "\"pass\""))
        }
        let client = APIClient(baseURL: base, session: session)
        var seen: [ScanStatus] = []
        for try await scan in client.updates(scanID: "0123456789", every: .milliseconds(1)) {
            seen.append(scan.status)
        }
        // Identical polls are not repeated; the stream ends on `done`.
        #expect(seen == [.processing, .done])
        #expect(StubTransport.requests.count == 4)
    }
}

final class Counter: @unchecked Sendable {
    private var value = 0
    private let lock = NSLock()
    func next() -> Int { lock.withLock { defer { value += 1 }; return value } }
}

@Suite("Multipart form")
struct MultipartTests {
    @Test func quotingDropsHeaderBreakingCharacters() {
        #expect(MultipartForm.quoted("a\"b\r\nc") == "\"abc\"")
    }

    @Test func writesFieldsFileAndClosingBoundary() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appending(path: "c.xyz")
        try Data("1 2 3\n".utf8).write(to: file)

        var form = MultipartForm(boundary: "B")
        form.addField("crs", "EPSG:25832")
        form.setFile(field: "file", filename: "c.xyz", contentsOf: file)
        let out = dir.appending(path: "body")
        let size = try form.write(to: out)
        let body = try String(contentsOf: out, encoding: .utf8)
        #expect(
            body == "--B\r\nContent-Disposition: form-data; name=\"crs\"\r\n\r\nEPSG:25832\r\n"
                + "--B\r\nContent-Disposition: form-data; name=\"file\"; filename=\"c.xyz\"\r\n"
                + "Content-Type: application/octet-stream\r\n\r\n1 2 3\n\r\n--B--\r\n")
        #expect(size == Int64(body.utf8.count))
    }
}
