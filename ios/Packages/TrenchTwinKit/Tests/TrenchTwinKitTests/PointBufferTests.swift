import Foundation
import Testing

@testable import TrenchTwinKit

/// Builds a TTP1 buffer exactly as docs/api.md lays it out.
func ttp1(
    positions: [SIMD3<Float>], labels: [UInt8], rgb: [SIMD3<UInt8>]? = nil, intensity: [UInt8]? = nil,
    magic: UInt32 = 0x5454_5031
) -> Data {
    var data = Data()
    func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
    u32(magic)
    u32(UInt32(positions.count))
    u32((rgb == nil ? 0 : 1) | (intensity == nil ? 0 : 2))
    u32(0)
    for p in positions { for c in [p.x, p.y, p.z] { u32(c.bitPattern) } }
    data.append(contentsOf: labels)
    if let rgb { for c in rgb { data.append(contentsOf: [c.x, c.y, c.z]) } }
    if let intensity { data.append(contentsOf: intensity) }
    return data
}

@Suite("TTP1 point buffer")
struct PointBufferTests {
    @Test func decodesPositionsLabelsAndColours() throws {
        let data = ttp1(
            positions: [SIMD3(1, 2, 3), SIMD3(-0.5, 0, 9)], labels: [3, 4],
            rgb: [SIMD3(1, 2, 3), SIMD3(250, 251, 252)], intensity: [7, 8])
        let buffer = try PointBuffer(data: data)
        #expect(buffer.count == 2)
        #expect(buffer.positions == [SIMD3(1, 2, 3), SIMD3(-0.5, 0, 9)])
        #expect(buffer.labels.map { PointLabel(rawValue: $0) } == [.floor, .utility])
        #expect(buffer.colors == [SIMD3(1, 2, 3), SIMD3(250, 251, 252)])
        #expect(buffer.intensity == [7, 8])
    }

    @Test func optionalChannelsStayNil() throws {
        let buffer = try PointBuffer(data: ttp1(positions: [.zero], labels: [1]))
        #expect(buffer.colors == nil)
        #expect(buffer.intensity == nil)
    }

    @Test func rejectsWrongMagic() {
        #expect(throws: PointBuffer.Failure.badMagic(0xDEAD_BEEF)) {
            try PointBuffer(data: ttp1(positions: [.zero], labels: [0], magic: 0xDEAD_BEEF))
        }
    }

    @Test func rejectsTruncatedBody() {
        let full = ttp1(positions: [.zero, .one], labels: [0, 1], rgb: [.zero, .zero])
        #expect(throws: PointBuffer.Failure.truncated(expected: full.count, actual: full.count - 1)) {
            try PointBuffer(data: full.dropLast())
        }
    }

    @Test func rejectsShortHeader() {
        #expect(throws: PointBuffer.Failure.tooShort) { try PointBuffer(data: Data([0x31, 0x50])) }
    }
}
