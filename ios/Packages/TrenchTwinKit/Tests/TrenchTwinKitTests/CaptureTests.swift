import Foundation
import Testing
import simd

@testable import TrenchTwinKit

/// A depth map of `depth` everywhere, seen by a 4×4-pixel camera with its principal point
/// in the middle and a 2-pixel focal length.
func flatFrame(
    depth: Float = 2, width: Int = 4, height: Int = 4, confidence: [UInt8]? = nil,
    pose: simd_float4x4 = matrix_identity_float4x4
) -> DepthFrame {
    let k = simd_float3x3(columns: ([2, 0, 0], [0, 2, 0], [Float(width) / 2, Float(height) / 2, 1]))
    return DepthFrame(
        width: width, height: height, depth: Array(repeating: depth, count: width * height),
        confidence: confidence, intrinsics: k, cameraToWorld: pose)
}

@Suite("LiDAR depth to points")
struct DepthFrameTests {
    @Test func principalPointLiesStraightAhead() throws {
        let samples = flatFrame().samples(step: 1, minConfidence: 0)
        // Pixel (2, 2) is the principal point: ARKit cameras look down -z.
        let centre = try #require(samples.first { $0.uv == SIMD2(2.5 / 4, 2.5 / 4) })
        #expect(simd_distance(centre.position, [0, 0, -2]) < 1e-6)
    }

    @Test func imageRightIsCameraRightAndImageDownIsCameraDown() throws {
        let samples = flatFrame().samples(step: 1, minConfidence: 0)
        // Pixel (3, 3): one pixel right of and below the principal point, f = 2 px, depth 2 m.
        let corner = try #require(samples.first { $0.uv == SIMD2(3.5 / 4, 3.5 / 4) })
        #expect(simd_distance(corner.position, [1, -1, -2]) < 1e-6)
    }

    @Test func poseMovesPointsIntoTheWorld() throws {
        // Camera 1.5 m up at x = 1, turned 90° left: it looks along -x.
        var pose = simd_float4x4(simd_quatf(angle: .pi / 2, axis: [0, 1, 0]))
        pose.columns.3 = [1, 1.5, 0, 1]
        let samples = flatFrame(pose: pose).samples(step: 1, minConfidence: 0)
        let centre = try #require(samples.first { $0.uv == SIMD2(2.5 / 4, 2.5 / 4) })
        #expect(simd_distance(centre.position, [-1, 1.5, 0]) < 1e-5)
    }

    @Test func stepSkipsPixels() {
        #expect(flatFrame().samples(step: 1, minConfidence: 0).count == 16)
        #expect(flatFrame().samples(step: 2, minConfidence: 0).count == 4)
    }

    @Test func dropsLowConfidenceAndOutOfRangeDepths() {
        var frame = flatFrame(confidence: Array(repeating: 2, count: 16))
        frame.confidence?[0] = 1  // medium
        frame.depth[1] = 0.1  // too close
        frame.depth[2] = 9  // beyond the range
        frame.depth[3] = .nan
        let samples = frame.samples(step: 1, depthRange: 0.3...4, minConfidence: 2)
        #expect(samples.count == 12)
    }

    @Test func intrinsicsScaleToTheDepthMapResolution() {
        let k = simd_float3x3(columns: ([1440, 0, 0], [0, 1440, 0], [960, 720, 1]))
        let scaled = DepthFrame.scale(intrinsics: k, from: [1920, 1440], to: [256, 192])
        #expect(abs(scaled.columns.0.x - 192) < 1e-4)
        #expect(abs(scaled.columns.1.y - 192) < 1e-4)
        #expect(abs(scaled.columns.2.x - 128) < 1e-4)
        #expect(abs(scaled.columns.2.y - 96) < 1e-4)
    }

    @Test func medianDepthIgnoresInvalidPixels() {
        var frame = flatFrame(depth: 1)
        frame.depth[0] = 3
        frame.depth[1] = .nan
        frame.depth[2] = 0
        #expect(frame.medianDepth(step: 1) == 1)
        #expect(flatFrame(depth: .nan).medianDepth(step: 1) == nil)
    }

    @Test func centreDepthReadsOnlyTheMiddleOfTheView() {
        var frame = flatFrame(depth: 3, width: 20, height: 20)
        for v in 8..<12 { for u in 8..<12 { frame.depth[v * 20 + u] = 1.2 } }
        #expect(frame.centreDepth(fraction: 0.2) == 1.2)
        #expect(flatFrame(depth: .nan, width: 20, height: 20).centreDepth() == nil)
    }
}

@Suite("Camera colour")
struct CameraColourTests {
    @Test(arguments: [
        (UInt8(255), UInt8(128), UInt8(128), SIMD3<UInt8>(255, 255, 255)),
        (0, 128, 128, SIMD3(0, 0, 0)),
        (76, 85, 255, SIMD3(255, 0, 0)),
        (150, 44, 21, SIMD3(0, 255, 0)),
        (29, 255, 107, SIMD3(0, 0, 255)),
    ])
    func fullRangeBT601(y: UInt8, cb: UInt8, cr: UInt8, rgb: SIMD3<UInt8>) {
        let out = CameraColour.rgb(y: y, cb: cb, cr: cr)
        let diff = SIMD3<Int>(truncatingIfNeeded: out) &- SIMD3<Int>(truncatingIfNeeded: rgb)
        #expect(abs(diff.x) <= 2 && abs(diff.y) <= 2 && abs(diff.z) <= 2, "\(out) vs \(rgb)")
    }
}

@Suite("Voxel accumulator")
struct VoxelAccumulatorTests {
    func point(_ p: SIMD3<Float>, _ c: SIMD3<UInt8> = [100, 100, 100]) -> ColoredPoint {
        ColoredPoint(position: p, color: c)
    }

    @Test func pointsInOneVoxelMergeToTheirMean() {
        var cloud = VoxelAccumulator(voxelSize: 0.01)
        let added = cloud.insert([point([0.001, 0.001, 0.001], [0, 0, 0]), point([0.003, 0.005, 0.007], [100, 50, 10])])
        #expect(added == 1)
        #expect(cloud.count == 1)
        #expect(simd_distance(cloud.positions[0], [0.002, 0.003, 0.004]) < 1e-6)
        #expect(cloud.colors[0] == [50, 25, 5])
    }

    @Test func neighboursAcrossZeroStaySeparate() {
        var cloud = VoxelAccumulator(voxelSize: 0.01)
        cloud.insert([point([-0.004, 0, 0]), point([0.004, 0, 0]), point([0, -0.004, 0]), point([0, 0, -0.004])])
        #expect(cloud.count == 4)
    }

    @Test func keepsFirstSeenOrder() {
        var cloud = VoxelAccumulator(voxelSize: 0.01)
        cloud.insert([point([1, 0, 0]), point([0, 1, 0])])
        cloud.insert([point([0, 0, 1]), point([1.001, 0, 0])])
        #expect(cloud.count == 3)
        #expect(cloud.positions.map(\.x).map { $0.rounded() } == [1, 0, 0])
        #expect(cloud.positions.map(\.z).map { $0.rounded() } == [0, 0, 1])
    }

    @Test func stopsGrowingAtCapacityButStillRefines() {
        var cloud = VoxelAccumulator(voxelSize: 0.01, capacity: 2)
        cloud.insert([point([0, 0, 0]), point([1, 0, 0])])
        #expect(cloud.isFull)
        let added = cloud.insert([point([2, 0, 0]), point([0.004, 0, 0])])
        #expect(added == 0)
        #expect(cloud.count == 2)
        #expect(abs(cloud.positions[0].x - 0.002) < 1e-6)
    }

    @Test func plyIsZUp() throws {
        var cloud = VoxelAccumulator(voxelSize: 0.01)
        // ARKit world: y is up. TrenchTwin: z is up.
        cloud.insert([point([1, 2, 3], [9, 8, 7])])
        let data = try cloud.ply()
        let body = [UInt8](data.suffix(15))
        func f32(_ o: Int) -> Float {
            Float(bitPattern: UInt32(body[o]) | UInt32(body[o + 1]) << 8 | UInt32(body[o + 2]) << 16
                | UInt32(body[o + 3]) << 24)
        }
        #expect([f32(0), f32(4), f32(8)] == [1, -3, 2])
        #expect(Array(body[12..<15]) == [9, 8, 7])
    }

    @Test func countsObservationsAndReportsWhatEachInsertTouched() {
        var cloud = VoxelAccumulator(voxelSize: 0.01)
        var touched: [Int32] = []
        cloud.insert([point([0, 0, 0]), point([1, 0, 0])], touched: &touched)
        #expect(touched == [0, 1])
        touched = []
        cloud.insert([point([1.002, 0, 0]), point([1.004, 0, 0])], touched: &touched)
        #expect(touched == [1, 1])
        #expect(cloud.observations == [1, 3])
    }

    @Test func removeAllStartsOver() {
        var cloud = VoxelAccumulator(voxelSize: 0.01)
        cloud.insert([point([1, 0, 0])])
        cloud.removeAll()
        #expect(cloud.count == 0)
        #expect(cloud.insert([point([1, 0, 0])]) == 1)
    }
}

@Suite("Capture guidance")
struct CaptureGuidanceTests {
    func hint(
        _ tracking: TrackingQuality = .normal, speed: Float = 0.2, depth: Float? = 1.5, recording: Bool = true,
        full: Bool = false
    ) -> CaptureHint {
        CaptureGuidance.hint(tracking: tracking, speed: speed, medianDepth: depth, isRecording: recording, isFull: full)
    }

    @Test func trackingProblemsComeFirst() {
        #expect(hint(.initializing, speed: 3, depth: nil) == .startTracking)
        #expect(hint(.unavailable) == .startTracking)
        #expect(hint(.relocalizing, speed: 3) == .relocalize)
        #expect(hint(.excessiveMotion) == .slowDown)
        #expect(hint(.insufficientFeatures) == .lowDetail)
    }

    @Test func distanceAndSpeed() {
        #expect(hint(speed: CaptureGuidance.maxSpeed + 0.1) == .slowDown)
        #expect(hint(depth: CaptureGuidance.depthRange.upperBound + 0.5) == .moveCloser)
        #expect(hint(depth: nil) == .moveCloser)
        #expect(hint(depth: CaptureGuidance.depthRange.lowerBound - 0.1) == .moveBack)
    }

    @Test func steadyStates() {
        #expect(hint(recording: false) == .ready)
        #expect(hint() == .scanning)
        #expect(hint(full: true) == .full)
        #expect(!CaptureHint.scanning.isWarning)
        #expect(CaptureHint.slowDown.isWarning)
    }

    @Test func aHintMustHoldBeforeItShows() {
        var debouncer = HintDebouncer(hold: 0.5)
        #expect(debouncer.update(.scanning, at: 0) == .scanning)
        #expect(debouncer.update(.slowDown, at: 0.1) == .scanning)
        #expect(debouncer.update(.scanning, at: 0.2) == .scanning)
        #expect(debouncer.update(.slowDown, at: 0.3) == .scanning)
        #expect(debouncer.update(.slowDown, at: 0.9) == .slowDown)
    }
}

@Suite("Camera speed")
struct MotionMeterTests {
    @Test func steadyWalkReadsItsSpeed() {
        var meter = MotionMeter()
        for i in 0...120 {
            let t = Double(i) / 60
            meter.update(position: [Float(t) * 0.5, 1.4, 0], time: t)
        }
        #expect(abs(meter.speed - 0.5) < 0.01)
    }

    @Test func aGapInFramesStartsOver() {
        var meter = MotionMeter()
        meter.update(position: [0, 0, 0], time: 0)
        meter.update(position: [0.01, 0, 0], time: 1.0 / 60)
        // Two seconds later and 5 m away (an interruption): not a 2.5 m/s dash.
        meter.update(position: [5, 0, 0], time: 2)
        #expect(meter.speed == 0)
    }
}

@Suite("Scanned length")
struct ScanExtentTests {
    /// A strip of ground `length` × `width` at any heading, in ARKit's frame (y up), with
    /// heights that vary: only the plan counts.
    func strip(length: Float = 6, width: Float = 0.6, heading: Float) -> [SIMD3<Float>] {
        let along = SIMD2(cos(heading), sin(heading))
        let across = SIMD2(-sin(heading), cos(heading))
        var points: [SIMD3<Float>] = []
        for i in 0...600 {
            for j in 0...6 {
                let p = along * (Float(i) / 600 - 0.5) * length + across * (Float(j) / 6 - 0.5) * width + [3, -2]
                points.append([p.x, -1.2 + Float(j % 2) * 0.5, p.y])
            }
        }
        return points
    }

    @Test(arguments: [Float(0), 0.6, Float.pi / 2, 2.6])
    func lengthFollowsTheMainDirection(heading: Float) {
        let length = ScanExtent.length(of: strip(heading: heading))
        #expect(abs(length - 6) < 0.1, "\(length)")
    }

    @Test func aStrayPointDoesNotStretchIt() {
        var points = strip(heading: 0.3)
        points.append([40, 0, 40])
        let length = ScanExtent.length(of: points)
        #expect(abs(length - 6) < 0.1, "\(length)")
    }

    @Test func samplingEveryNthPointGivesTheSameLength() {
        let points = strip(heading: 1)
        #expect(abs(ScanExtent.length(of: points, step: 7) - ScanExtent.length(of: points)) < 0.05)
    }

    @Test func tooFewPointsHaveNoLength() {
        #expect(ScanExtent.length(of: []) == 0)
        #expect(ScanExtent.length(of: [[1, 0, 1]]) == 0)
    }
}
