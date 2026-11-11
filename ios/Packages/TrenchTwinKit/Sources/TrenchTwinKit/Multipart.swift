import Foundation

/// Builds a `multipart/form-data` body on disk so large point clouds can be uploaded
/// with `URLSession.upload(fromFile:)` (which reports progress) without loading them twice.
public struct MultipartForm: Sendable {
    public let boundary: String
    private var fields: [(name: String, value: String)] = []
    private var file: (field: String, filename: String, url: URL)?

    public init(boundary: String = "TrenchTwin-\(UUID().uuidString)") {
        self.boundary = boundary
    }

    public var contentType: String { "multipart/form-data; boundary=\(boundary)" }

    public mutating func addField(_ name: String, _ value: String) {
        fields.append((name, value))
    }

    public mutating func setFile(field: String, filename: String, contentsOf url: URL) {
        file = (field, filename, url)
    }

    /// Quotes a header parameter, dropping characters that would break the header line.
    static func quoted(_ s: String) -> String {
        let cleaned = s.unicodeScalars.filter { $0 != "\"" && $0 != "\r" && $0 != "\n" }
        return "\"\(String(String.UnicodeScalarView(cleaned)))\""
    }

    /// Writes the full body to `destination` and returns its size in bytes.
    @discardableResult
    public func write(to destination: URL) throws -> Int64 {
        FileManager.default.createFile(atPath: destination.path, contents: nil)
        let out = try FileHandle(forWritingTo: destination)
        defer { try? out.close() }
        var written: Int64 = 0
        func put(_ string: String) throws {
            let data = Data(string.utf8)
            try out.write(contentsOf: data)
            written += Int64(data.count)
        }
        for field in fields {
            try put("--\(boundary)\r\n")
            try put("Content-Disposition: form-data; name=\(Self.quoted(field.name))\r\n\r\n")
            try put("\(field.value)\r\n")
        }
        if let file {
            try put("--\(boundary)\r\n")
            try put(
                "Content-Disposition: form-data; name=\(Self.quoted(file.field)); filename=\(Self.quoted(file.filename))\r\n"
            )
            try put("Content-Type: application/octet-stream\r\n\r\n")
            let input = try FileHandle(forReadingFrom: file.url)
            defer { try? input.close() }
            while let chunk = try input.read(upToCount: 1 << 20), !chunk.isEmpty {
                try out.write(contentsOf: chunk)
                written += Int64(chunk.count)
            }
            try put("\r\n")
        }
        try put("--\(boundary)--\r\n")
        return written
    }
}
