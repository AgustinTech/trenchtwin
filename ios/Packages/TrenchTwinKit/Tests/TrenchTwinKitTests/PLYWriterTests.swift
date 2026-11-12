import Foundation
import Testing

@testable import TrenchTwinKit

@Suite("PLY writer")
struct PLYWriterTests {
    func split(_ data: Data) throws -> (header: [String], body: Data) {
        let marker = Data("end_header\n".utf8)
        let range = try #require(data.range(of: marker))
        let header = String(decoding: data[..<range.upperBound], as: UTF8.self)
        return (header.split(separator: "\n").map(String.init), data[range.upperBound...])
    }

    @Test func headerDescribesColouredVertices() throws {
        let data = try PLYWriter.encode(
            points: [SIMD3(1, 2, 3), SIMD3(-1, 0, 0.5)], colors: [SIMD3(255, 0, 7), SIMD3(1, 2, 3)])
        let (header, body) = try split(data)
        #expect(header[0] == "ply")
        #expect(header[1] == "format binary_little_endian 1.0")
        #expect(header.contains("element vertex 2"))
        #expect(
            header.filter { $0.hasPrefix("property") } == [
                "property float x", "property float y", "property float z",
                "property uchar red", "property uchar green", "property uchar blue",
            ])
        #expect(body.count == 2 * 15)
    }

    @Test func bodyIsLittleEndianFloat32ThenRGB() throws {
        let data = try PLYWriter.encode(points: [SIMD3(1.5, -2, 0.25)], colors: [SIMD3(10, 20, 30)])
        let body = [UInt8](try split(data).body)
        func f32(_ o: Int) -> Float {
            Float(bitPattern: UInt32(body[o]) | UInt32(body[o + 1]) << 8 | UInt32(body[o + 2]) << 16
                | UInt32(body[o + 3]) << 24)
        }
        #expect([f32(0), f32(4), f32(8)] == [1.5, -2, 0.25])
        #expect(Array(body[12..<15]) == [10, 20, 30])
    }

    @Test func withoutColoursWritesOnlyPositions() throws {
        let data = try PLYWriter.encode(points: [SIMD3(0, 0, 0), SIMD3(1, 1, 1), SIMD3(2, 2, 2)])
        let (header, body) = try split(data)
        #expect(!header.contains("property uchar red"))
        #expect(body.count == 3 * 12)
    }

    @Test func emptyCloudIsAValidFile() throws {
        let (header, body) = try split(try PLYWriter.encode(points: []))
        #expect(header.contains("element vertex 0"))
        #expect(body.isEmpty)
    }

    @Test func colourCountMustMatch() {
        #expect(throws: PLYWriter.Failure.colorCountMismatch(points: 2, colors: 1)) {
            try PLYWriter.encode(points: [.zero, .one], colors: [SIMD3(0, 0, 0)])
        }
    }

    @Test func commentCannotBreakTheHeader() throws {
        let data = try PLYWriter.encode(points: [.zero], comment: "two\nlines")
        let (header, _) = try split(data)
        #expect(header.contains("comment two lines"))
    }

    @Test func zUpMatchesTheEngineRotation() {
        // ARKit gravity points along -y; TrenchTwin's along -z.
        #expect(zUp(fromYUp: SIMD3(0, -1, 0)) == SIMD3(0, 0, -1))
        // ARKit's camera looks along -z at start; that horizontal direction becomes +y.
        #expect(zUp(fromYUp: SIMD3(0, 0, -1)) == SIMD3(0, 1, 0))
        #expect(zUp(fromYUp: SIMD3(1, 0, 0)) == SIMD3(1, 0, 0))
        // A proper rotation keeps handedness: (x × y) · z stays +1.
        let x = zUp(fromYUp: SIMD3(1, 0, 0))
        let y = zUp(fromYUp: SIMD3(0, 1, 0))
        let z = zUp(fromYUp: SIMD3(0, 0, 1))
        let cross = SIMD3(x.y * y.z - x.z * y.y, x.z * y.x - x.x * y.z, x.x * y.y - x.y * y.x)
        #expect((cross * z).sum() == 1)
    }
}
