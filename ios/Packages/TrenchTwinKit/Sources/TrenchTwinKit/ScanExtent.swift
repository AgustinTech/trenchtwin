import simd

/// How far a scan reaches along its main horizontal direction: for a trench, the length
/// captured so far. Points are in ARKit's frame (y up); heights are ignored, so the trench's
/// depth and the slope of the ground don't count.
public enum ScanExtent {
    /// Share of points ignored at each end, so a stray reflection doesn't stretch the length.
    static let trim: Float = 0.005

    /// Uses every `step`-th point, which keeps the cost flat as the cloud grows.
    public static func length(of points: [SIMD3<Float>], step: Int = 1) -> Float {
        let indices = stride(from: 0, to: points.count, by: max(step, 1))
        let plan = indices.map { SIMD2(points[$0].x, points[$0].z) }
        guard plan.count >= 2 else { return 0 }
        let mean = plan.reduce(.zero, +) / Float(plan.count)
        var xx: Float = 0
        var zz: Float = 0
        var xz: Float = 0
        for p in plan {
            let d = p - mean
            xx += d.x * d.x
            zz += d.y * d.y
            xz += d.x * d.y
        }
        // Principal axis of the plan's spread.
        let angle = 0.5 * atan2(2 * xz, xx - zz)
        let axis = SIMD2(cos(angle), sin(angle))
        let along = plan.map { simd_dot($0, axis) }.sorted()
        let cut = Int(Float(along.count - 1) * trim)
        return along[along.count - 1 - cut] - along[cut]
    }
}
