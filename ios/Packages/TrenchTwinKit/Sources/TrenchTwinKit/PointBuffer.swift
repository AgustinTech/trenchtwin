import Foundation

/// Per-point class written by the engine (`trenchtwin.model.Label`). Values are stable.
public enum PointLabel: UInt8, CaseIterable, Sendable {
    case unclassified = 0, ground, wall, floor, utility, noise
}

/// Decoded `GET /api/scans/{id}/points` response ("TTP1", little-endian; docs/api.md).
public struct PointBuffer: Sendable {
    public static let magic: UInt32 = 0x5454_5031

    public enum Failure: Error, Equatable {
        case tooShort
        case badMagic(UInt32)
        case truncated(expected: Int, actual: Int)
    }

    /// LOCAL coordinates, same frame as the analysis JSON.
    public var positions: [SIMD3<Float>]
    public var labels: [UInt8]
    public var colors: [SIMD3<UInt8>]?
    public var intensity: [UInt8]?

    public var count: Int { positions.count }

    public init(data: Data) throws(Failure) {
        guard data.count >= 16 else { throw .tooShort }
        let bytes = [UInt8](data)
        func u32(_ at: Int) -> UInt32 {
            UInt32(bytes[at]) | UInt32(bytes[at + 1]) << 8 | UInt32(bytes[at + 2]) << 16
                | UInt32(bytes[at + 3]) << 24
        }
        let magic = u32(0)
        guard magic == Self.magic else { throw .badMagic(magic) }
        let n = Int(u32(4))
        let flags = u32(8)
        let hasRGB = flags & 1 != 0
        let hasIntensity = flags & 2 != 0
        let expected = 16 + n * 12 + n + (hasRGB ? n * 3 : 0) + (hasIntensity ? n : 0)
        guard bytes.count >= expected else { throw .truncated(expected: expected, actual: bytes.count) }

        var positions = [SIMD3<Float>](repeating: .zero, count: n)
        for i in 0..<n {
            let o = 16 + i * 12
            positions[i] = SIMD3(
                Float(bitPattern: u32(o)), Float(bitPattern: u32(o + 4)), Float(bitPattern: u32(o + 8)))
        }
        var cursor = 16 + n * 12
        labels = Array(bytes[cursor..<cursor + n])
        cursor += n
        if hasRGB {
            var rgb = [SIMD3<UInt8>](repeating: .zero, count: n)
            for i in 0..<n {
                let o = cursor + i * 3
                rgb[i] = SIMD3(bytes[o], bytes[o + 1], bytes[o + 2])
            }
            colors = rgb
            cursor += n * 3
        } else {
            colors = nil
        }
        intensity = hasIntensity ? Array(bytes[cursor..<cursor + n]) : nil
        self.positions = positions
    }
}
