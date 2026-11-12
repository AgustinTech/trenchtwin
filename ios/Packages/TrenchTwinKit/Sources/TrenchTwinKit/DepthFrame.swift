import simd

/// One LiDAR depth map, copied out of ARKit's pixel buffers so it can be processed off the
/// main thread without holding on to the `ARFrame`.
public struct DepthFrame: Sendable {
    public var width: Int
    public var height: Int
    /// Metres along the viewing axis, row-major, `width × height`. NaN or 0 where unknown.
    public var depth: [Float]
    /// ARKit confidence per pixel (0 low, 1 medium, 2 high); `nil` treats every pixel as high.
    public var confidence: [UInt8]?
    /// Pinhole intrinsics for this map's resolution: columns (fx, 0, 0), (0, fy, 0), (cx, cy, 1).
    public var intrinsics: simd_float3x3
    /// Camera to ARKit world. Camera space: x right, y up, looking down -z; image rows run down.
    public var cameraToWorld: simd_float4x4

    public init(
        width: Int, height: Int, depth: [Float], confidence: [UInt8]?, intrinsics: simd_float3x3,
        cameraToWorld: simd_float4x4
    ) {
        self.width = width
        self.height = height
        self.depth = depth
        self.confidence = confidence
        self.intrinsics = intrinsics
        self.cameraToWorld = cameraToWorld
    }

    /// A measured pixel: its world position and where it sits in the image (0...1, top-left
    /// origin), which also locates its colour in the camera image.
    public struct Sample: Sendable, Equatable {
        public var position: SIMD3<Float>
        public var uv: SIMD2<Float>
    }

    /// ARKit reports intrinsics for the colour image; the depth map is smaller.
    public static func scale(intrinsics k: simd_float3x3, from image: SIMD2<Float>, to map: SIMD2<Float>)
        -> simd_float3x3
    {
        let s = map / image
        return simd_float3x3(
            columns: (
                [k.columns.0.x * s.x, 0, 0], [0, k.columns.1.y * s.y, 0],
                [k.columns.2.x * s.x, k.columns.2.y * s.y, 1]
            ))
    }

    /// World positions of every `step`-th pixel whose depth is in `depthRange` and whose
    /// confidence is at least `minConfidence`.
    public func samples(step: Int = 2, depthRange: ClosedRange<Float> = 0.3...3.5, minConfidence: UInt8 = 2)
        -> [Sample]
    {
        let step = max(step, 1)
        let fx = intrinsics.columns.0.x
        let fy = intrinsics.columns.1.y
        let cx = intrinsics.columns.2.x
        let cy = intrinsics.columns.2.y
        var out: [Sample] = []
        out.reserveCapacity((width / step + 1) * (height / step + 1))
        for v in stride(from: 0, to: height, by: step) {
            for u in stride(from: 0, to: width, by: step) {
                let i = v * width + u
                let d = depth[i]
                // `contains` is false for NaN, so unknown depths drop out here too.
                guard depthRange.contains(d) else { continue }
                if let confidence, confidence[i] < minConfidence { continue }
                let camera = SIMD4<Float>((Float(u) - cx) * d / fx, -(Float(v) - cy) * d / fy, -d, 1)
                let world = cameraToWorld * camera
                let uv = SIMD2((Float(u) + 0.5) / Float(width), (Float(v) + 0.5) / Float(height))
                out.append(Sample(position: SIMD3(world.x, world.y, world.z), uv: uv))
            }
        }
        return out
    }

    /// Median of the known depths, or `nil` when the sensor sees nothing.
    public func medianDepth(step: Int = 4) -> Float? {
        let step = max(step, 1)
        var values: [Float] = []
        for v in stride(from: 0, to: height, by: step) {
            for u in stride(from: 0, to: width, by: step) {
                let d = depth[v * width + u]
                if d.isFinite, d > 0 { values.append(d) }
            }
        }
        guard !values.isEmpty else { return nil }
        values.sort()
        return values[values.count / 2]
    }

    /// Median depth of the window in the middle of the view, `fraction` of the map wide and
    /// high: the distance to whatever the centre of the screen points at.
    public func centreDepth(fraction: Float = 0.1) -> Float? {
        let halfWidth = max(Int(Float(width) * fraction / 2), 1)
        let halfHeight = max(Int(Float(height) * fraction / 2), 1)
        var values: [Float] = []
        for v in (height / 2 - halfHeight)..<(height / 2 + halfHeight) {
            for u in (width / 2 - halfWidth)..<(width / 2 + halfWidth) {
                let d = depth[v * width + u]
                if d.isFinite, d > 0 { values.append(d) }
            }
        }
        guard !values.isEmpty else { return nil }
        values.sort()
        return values[values.count / 2]
    }
}

/// Colour of the camera image, which ARKit delivers as full-range BT.601 YCbCr.
public enum CameraColour {
    public static func rgb(y: UInt8, cb: UInt8, cr: UInt8) -> SIMD3<UInt8> {
        let luma = Float(y)
        let b = Float(cb) - 128
        let r = Float(cr) - 128
        let rgb = SIMD3(luma + 1.402 * r, luma - 0.344136 * b - 0.714136 * r, luma + 1.772 * b)
        let clamped = simd_clamp(rgb.rounded(.toNearestOrEven), SIMD3(repeating: 0), SIMD3(repeating: 255))
        return SIMD3<UInt8>(clamped)
    }
}
