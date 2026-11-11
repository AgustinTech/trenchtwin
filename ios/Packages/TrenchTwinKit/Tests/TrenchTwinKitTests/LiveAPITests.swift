import Foundation
import Testing

@testable import TrenchTwinKit

/// Box trench sampled the way an ARKit capture would hand it over: y up, axis at an
/// arbitrary heading, ground below the starting camera. Deterministic jitter of ±2 mm.
func syntheticARKitTrench(
    length: Float, width: Float, depth: Float, heading: Float, spacing: Float = 0.025
) -> [SIMD3<Float>] {
    var state: UInt64 = 42
    func jitter() -> Float {  // SplitMix64, mapped to ±2 mm
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        z ^= z >> 31
        return (Float(z >> 40) / Float(1 << 24) - 0.5) * 0.004
    }
    let along = SIMD3<Float>(cos(heading), 0, sin(heading))
    let across = SIMD3<Float>(-sin(heading), 0, cos(heading))
    let up = SIMD3<Float>(0, 1, 0)
    let groundY: Float = -1.4
    func point(_ s: Float, _ t: Float, _ h: Float) -> SIMD3<Float> {
        s * along + t * across + (groundY + h) * up + SIMD3(jitter(), jitter(), jitter())
    }
    func steps(_ a: Float, _ b: Float) -> [Float] {
        stride(from: a, through: b, by: spacing).map { $0 }
    }
    var points: [SIMD3<Float>] = []
    let half = width / 2
    for s in steps(-1.5, length + 1.5) {
        for t in steps(-2, 2) where !(abs(t) < half && s > 0 && s < length) {
            points.append(point(s, t, 0))
        }
    }
    for s in steps(0, length) {
        for h in steps(-depth, 0) {
            points.append(point(s, -half, h))
            points.append(point(s, half, h))
        }
        for t in steps(-half, half) { points.append(point(s, t, -depth)) }
    }
    for t in steps(-half, half) {
        for h in steps(-depth, 0) {
            points.append(point(0, t, h))
            points.append(point(length, t, h))
        }
    }
    return points
}

/// Runs against a real `trenchtwin serve` when `TRENCHTWIN_API_URL` is set, e.g.
/// `TRENCHTWIN_API_URL=http://127.0.0.1:8000 swift test`. Proves that the PLY this package
/// writes, after the ARKit axis conversion, is read and measured correctly by the engine.
@Suite(
    "Live API", .serialized,
    .enabled(if: ProcessInfo.processInfo.environment["TRENCHTWIN_API_URL"] != nil))
struct LiveAPITests {
    let client = APIClient(
        baseURL: URL(string: ProcessInfo.processInfo.environment["TRENCHTWIN_API_URL"] ?? "http://127.0.0.1")!)

    @Test func healthAnswers() async throws {
        #expect(try await client.health().status == "ok")
    }

    @Test(.timeLimit(.minutes(2)))
    func capturedTrenchIsMeasured() async throws {
        let yUp = syntheticARKitTrench(length: 4, width: 0.8, depth: 1.2, heading: 0.52)
        let file = FileManager.default.temporaryDirectory.appending(path: "live-\(UUID()).ply")
        try PLYWriter.write(
            points: yUp.map { zUp(fromYUp: $0) }, colors: yUp.map { _ in SIMD3(120, 100, 80) }, to: file)
        defer { try? FileManager.default.removeItem(at: file) }

        let fractions = Fractions()
        let created = try await client.upload(file: file, name: "Swift live test") { fractions.add($0) }
        #expect(created.status != .failed)
        #expect(fractions.last == 1)

        // Swift has no async defer: run the checks, then always remove the scan.
        let outcome = await Result(catching: { () async throws in
            var final = created
            for try await scan in client.updates(scanID: created.id) { final = scan }
            #expect(final.status == .done, "\(final.error ?? "")")
            let metrics = try #require(final.metrics)
            #expect(abs(metrics.lengthM - 4) < 0.15, "length \(metrics.lengthM)")
            #expect(abs((metrics.widthBottomM ?? 0) - 0.8) < 0.05, "width \(metrics.widthBottomM ?? -1)")
            #expect(abs(metrics.depthMeanM - 1.2) < 0.05, "depth \(metrics.depthMeanM)")

            let detail = try await client.scan(id: created.id)
            #expect(detail.analysis?.qa.isEmpty == false)

            let slice = try await client.section(scanID: created.id, station: 2)
            #expect(abs(slice.depth - 1.2) < 0.05)

            let buffer = try await client.points(scanID: created.id, maxPoints: 5_000)
            #expect(buffer.count == 5_000)
            #expect(buffer.labels.contains(PointLabel.floor.rawValue))

            let report = try await client.download(.report, scanID: created.id)
            #expect(report.pathExtension == "html")
            #expect(try Data(contentsOf: report).count > 1_000)
        })
        try? await client.delete(scanID: created.id)
        try outcome.get()
    }
}

final class Fractions: @unchecked Sendable {
    private var values: [Double] = []
    private let lock = NSLock()
    func add(_ v: Double) { lock.withLock { values.append(v) } }
    var last: Double? { lock.withLock { values.last } }
}

extension Result where Failure == any Error {
    init(catching body: () async throws -> Success) async {
        do { self = .success(try await body()) } catch { self = .failure(error) }
    }
}
