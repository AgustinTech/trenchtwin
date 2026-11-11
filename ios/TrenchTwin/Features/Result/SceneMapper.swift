import Foundation
import simd
import TrenchTwinKit

/// Maps the analysis' LOCAL frame (metres, z up) into a RealityKit scene (y up), centred on
/// the middle of the trench so the orbit camera turns around it.
nonisolated struct SceneMapper: Sendable {
    let center: SIMD3<Double>

    init(analysis: Analysis) {
        let f = analysis.frame
        let origin = SIMD3(f.originLocal)
        let u = SIMD3(f.u)
        let w = SIMD3(f.w)
        center = origin + analysis.geometry.length / 2 * u - analysis.geometry.depthMean / 2 * w
    }

    init(center: SIMD3<Double>) {
        self.center = center
    }

    /// Local z-up position -> scene y-up position: (x, y, z) -> (x, z, -y).
    func scene(_ local: SIMD3<Double>) -> SIMD3<Float> {
        let p = local - center
        return SIMD3(Float(p.x), Float(p.z), Float(-p.y))
    }

    func scene(_ local: SIMD3<Float>) -> SIMD3<Float> {
        scene(SIMD3<Double>(local))
    }

    /// Directions rotate without the translation.
    func sceneDirection(_ local: SIMD3<Double>) -> SIMD3<Float> {
        simd_normalize(SIMD3(Float(local.x), Float(local.z), Float(-local.y)))
    }

    /// Local position of a point given in trench coordinates (station, offset across, height).
    static func local(analysis: Analysis, station: Double, offset: Double = 0, height: Double = 0) -> SIMD3<Double> {
        let f = analysis.frame
        return SIMD3(f.originLocal) + station * SIMD3(f.u) + offset * SIMD3(f.v) + height * SIMD3(f.w)
    }
}

extension SIMD3 where Scalar == Double {
    /// From the API's `[x, y, z]` arrays; missing components read as zero.
    nonisolated init(_ array: [Double]) {
        self.init(array.count > 0 ? array[0] : 0, array.count > 1 ? array[1] : 0, array.count > 2 ? array[2] : 0)
    }
}
