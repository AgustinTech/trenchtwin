import Foundation
import simd
import TrenchTwinKit

/// Maps the analysis' LOCAL frame (metres, z up) into a RealityKit scene (y up) expressed in
/// the trench's own frame: the axis runs along +x, up is +y, and the origin is the middle of
/// the trench at half depth. Every trench therefore opens in the same, readable pose.
///
/// Stations run from 0 at the start of the trench, but the frame origin sits at its middle:
/// the engine computes `stations = u + length / 2` (`trenchtwin/core/_pipeline.py`).
nonisolated struct SceneMapper: Sendable {
    let center: SIMD3<Double>
    let u: SIMD3<Double>
    let v: SIMD3<Double>
    let w: SIMD3<Double>

    init(analysis: Analysis) {
        let f = analysis.frame
        u = SIMD3(f.u)
        v = SIMD3(f.v)
        w = SIMD3(f.w)
        center = SIMD3(f.originLocal) - analysis.geometry.depthMean / 2 * w
    }

    init(center: SIMD3<Double>, u: SIMD3<Double> = [1, 0, 0], v: SIMD3<Double> = [0, 1, 0], w: SIMD3<Double> = [0, 0, 1]) {
        self.center = center
        self.u = u
        self.v = v
        self.w = w
    }

    /// (station, across, up) -> scene (x, y, z) = (station, up, -across). Right-handed:
    /// the frame has v = w × u, so u × w = -v must land on +z.
    private func toScene(_ d: SIMD3<Double>) -> SIMD3<Float> {
        SIMD3(Float(simd_dot(d, u)), Float(simd_dot(d, w)), Float(-simd_dot(d, v)))
    }

    func scene(_ local: SIMD3<Double>) -> SIMD3<Float> { toScene(local - center) }

    func scene(_ local: SIMD3<Float>) -> SIMD3<Float> { scene(SIMD3<Double>(local)) }

    /// Directions rotate without the translation.
    func sceneDirection(_ local: SIMD3<Double>) -> SIMD3<Float> { simd_normalize(toScene(local)) }

    /// Local position of a point given in trench coordinates (station from the start of the
    /// trench, offset across the axis, height above the frame origin).
    static func local(analysis: Analysis, station: Double, offset: Double = 0, height: Double = 0) -> SIMD3<Double> {
        let f = analysis.frame
        let along = station - analysis.geometry.length / 2
        return SIMD3(f.originLocal) + along * SIMD3(f.u) + offset * SIMD3(f.v) + height * SIMD3(f.w)
    }
}

extension SIMD3 where Scalar == Double {
    /// From the API's `[x, y, z]` arrays; missing components read as zero.
    nonisolated init(_ array: [Double]) {
        self.init(array.count > 0 ? array[0] : 0, array.count > 1 ? array[1] : 0, array.count > 2 ? array[2] : 0)
    }
}
