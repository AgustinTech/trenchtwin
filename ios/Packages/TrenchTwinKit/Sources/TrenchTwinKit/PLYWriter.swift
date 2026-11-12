import Foundation

/// Rotates an ARKit (y-up, right-handed) position into TrenchTwin's z-up frame.
///
/// Same rotation the engine applies to y-up files (`trenchtwin.io`, +90° about x):
/// `(x, y, z) -> (x, -z, y)`.
@inlinable
public func zUp(fromYUp p: SIMD3<Float>) -> SIMD3<Float> {
    SIMD3(p.x, -p.z, p.y)
}

/// Writes point clouds as binary little-endian Stanford PLY, the format the TrenchTwin
/// engine reads with `read_cloud` (x, y, z as float32, optional red/green/blue as uint8).
public enum PLYWriter {
    public enum Failure: Error, Equatable {
        case colorCountMismatch(points: Int, colors: Int)
    }

    /// The frame `encode` writes, as the upload fields `up_axis` and `units` (z up, metres).
    public static let upAxis = "z"
    public static let units = "m"

    /// Bytes per vertex: 3 × float32, plus 3 × uint8 when colours are written.
    static func stride(hasColor: Bool) -> Int { hasColor ? 15 : 12 }

    /// Encodes `points` (metres, z up) and optional per-point sRGB `colors` as PLY.
    public static func encode(
        points: [SIMD3<Float>],
        colors: [SIMD3<UInt8>]? = nil,
        comment: String = "TrenchTwin iOS LiDAR capture, metres, z up"
    ) throws(Failure) -> Data {
        if let colors, colors.count != points.count {
            throw .colorCountMismatch(points: points.count, colors: colors.count)
        }
        let hasColor = colors != nil
        var header = "ply\nformat binary_little_endian 1.0\n"
        // A newline inside a comment would end the header line early.
        header += "comment \(comment.replacingOccurrences(of: "\n", with: " "))\n"
        header += "element vertex \(points.count)\n"
        header += "property float x\nproperty float y\nproperty float z\n"
        if hasColor {
            header += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        }
        header += "end_header\n"

        let headerBytes = Data(header.utf8)
        let stride = stride(hasColor: hasColor)
        var data = Data(count: headerBytes.count + points.count * stride)
        data.replaceSubrange(0..<headerBytes.count, with: headerBytes)
        data.withUnsafeMutableBytes { raw in
            var offset = headerBytes.count
            for i in points.indices {
                let p = points[i]
                raw.storeBytes(of: p.x.bitPattern.littleEndian, toByteOffset: offset, as: UInt32.self)
                raw.storeBytes(of: p.y.bitPattern.littleEndian, toByteOffset: offset + 4, as: UInt32.self)
                raw.storeBytes(of: p.z.bitPattern.littleEndian, toByteOffset: offset + 8, as: UInt32.self)
                if let colors {
                    let c = colors[i]
                    raw[offset + 12] = c.x
                    raw[offset + 13] = c.y
                    raw[offset + 14] = c.z
                }
                offset += stride
            }
        }
        return data
    }

    /// Encodes and writes atomically to `url`.
    public static func write(
        points: [SIMD3<Float>], colors: [SIMD3<UInt8>]? = nil, to url: URL
    ) throws {
        try encode(points: points, colors: colors).write(to: url, options: .atomic)
    }
}
