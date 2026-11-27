import Foundation
import Testing
import simd

@testable import TrenchTwinKit

/// Ground at height 0 with a trench cut into it, on 5 cm points in ARKit's frame (y up).
/// `banks` is how far the ground runs past the opening; `oneBank` leaves out one long side.
func trenchScene(
    heading: Float = 0, width: Float = 0.8, length: Float = 5, depth: Float = 1.2, banks: Float = 1.2,
    oneBank: Bool = false
) -> [SIMD3<Float>] {
    let step: Float = 0.05
    let axis = SIMD2(cos(heading), sin(heading))
    let across = SIMD2(-axis.y, axis.x)
    func world(_ u: Float, _ v: Float, _ y: Float) -> SIMD3<Float> {
        let p = axis * u + across * v + SIMD2(3, -2)
        return SIMD3(p.x, y, p.y)
    }
    var points: [SIMD3<Float>] = []
    let (halfL, halfW) = (length / 2, width / 2)
    for u in stride(from: -halfL - banks, through: halfL + banks, by: step) {
        for v in stride(from: -halfW - banks, through: oneBank ? halfW : halfW + banks, by: step) {
            let inside = abs(u) < halfL && abs(v) < halfW
            points.append(world(u, v, inside ? -depth : 0))
        }
    }
    for y in stride(from: -depth, to: 0, by: step) {
        for u in stride(from: -halfL, through: halfL, by: step) {
            points.append(world(u, -halfW, y))
            points.append(world(u, halfW, y))
        }
        for v in stride(from: -halfW, through: halfW, by: step) {
            points.append(world(-halfL, v, y))
            points.append(world(halfL, v, y))
        }
    }
    return points
}

/// A 4 m × 5 m room: floor, walls and ceiling, with a table and a bed standing on the floor.
func roomScene() -> [SIMD3<Float>] {
    let step: Float = 0.05
    let (w, l, h): (Float, Float, Float) = (4, 5, 2.5)
    var points: [SIMD3<Float>] = []
    for x in stride(from: 0, through: w, by: step) {
        for z in stride(from: 0, through: l, by: step) {
            let onTable = x > 0.4 && x < 1.6 && z > 0.4 && z < 2
            let onBed = x > 2.2 && x < 3.8 && z > 2.5 && z < 4.6
            points.append([x, onTable ? 0.75 : onBed ? 0.5 : 0, z])
            points.append([x, h, z])
        }
    }
    for y in stride(from: 0, through: h, by: step) {
        for x in stride(from: 0, through: w, by: step) { points += [[x, y, 0], [x, y, l]] }
        for z in stride(from: 0, through: l, by: step) { points += [[0, y, z], [w, y, z]] }
    }
    return points
}

@Suite("Trench detection")
struct TrenchDetectorTests {
    @Test(arguments: [Float(0), 0.6, Float.pi / 2, 2.6])
    func findsATrenchAtAnyHeading(heading: Float) throws {
        let found = try #require(TrenchDetector.detect(points: trenchScene(heading: heading), cameraHeight: 1.4))
        #expect(found.confidence >= TrenchFocus.focusConfidence)
        #expect(abs(found.width - 0.8) < 0.2, "\(found.width)")
        #expect(abs(found.length - 5) < 0.4, "\(found.length)")
        #expect(abs(found.depth - 1.2) < 0.1, "\(found.depth)")
    }

    @Test(arguments: [Float(1.1), 1.4, 1.7])
    func aRoomIsNotATrench(phone: Float) {
        let found = TrenchDetector.detect(points: roomScene(), cameraHeight: phone)
        #expect((found?.confidence ?? 0) < TrenchFocus.unsureConfidence)
    }

    @Test func flatGroundIsNotATrench() {
        var points: [SIMD3<Float>] = []
        for x in stride(from: Float(0), to: 5, by: 0.05) {
            for z in stride(from: Float(0), to: 5, by: 0.05) { points.append([x, 0, z]) }
        }
        #expect(TrenchDetector.detect(points: points, cameraHeight: 1.4) == nil)
    }

    @Test func aShallowRutIsNotATrench() {
        #expect(TrenchDetector.detect(points: trenchScene(depth: 0.1), cameraHeight: 1.4) == nil)
    }

    @Test func nothingSeenFindsNothing() {
        #expect(TrenchDetector.detect(points: [], cameraHeight: 1.4) == nil)
    }

    @Test func invalidPointsAreIgnored() throws {
        var points = trenchScene()
        points.append([.nan, 0, 0])
        points.append([0, 0, .infinity])
        let found = try #require(TrenchDetector.detect(points: points, cameraHeight: 1.4))
        #expect(found.depth.isFinite)
        #expect(!found.region.contains([.nan, 0, 0]))
    }

    /// Heading 0: the trench runs along x through (3, -2), so its bank edge is at z = -2 ± 0.4.
    @Test func theRegionHoldsTheTrenchAndItsMarginOnly() throws {
        let found = try #require(TrenchDetector.detect(points: trenchScene(banks: 4), cameraHeight: 1.4))
        let edge: Float = -2 + 0.4
        #expect(found.region.contains([3, -1.2, -2]))
        #expect(found.region.contains([3, 0, edge + TrenchDetector.groundMargin - 0.2]))
        #expect(!found.region.contains([3, 0, edge + TrenchDetector.groundMargin + 0.4]))
        #expect(!found.region.contains([3 + 2.5 + TrenchDetector.groundMargin + 0.4, 0, -2]))
    }

    @Test func theOutlineLiesOnTheGroundAroundTheOpening() throws {
        let found = try #require(TrenchDetector.detect(points: trenchScene(heading: 0.6), cameraHeight: 1.4))
        #expect(found.outline.count >= 4)
        #expect(found.outline.allSatisfy { abs($0.y) < 0.05 })
    }

    @Test func oneBankIsLessSureThanTwo() throws {
        let both = try #require(TrenchDetector.detect(points: trenchScene(), cameraHeight: 1.4))
        let one = try #require(TrenchDetector.detect(points: trenchScene(oneBank: true), cameraHeight: 1.4))
        #expect(one.confidence < both.confidence)
    }

    @Test func muchStandingAboveTheGroundRulesACandidateOut() {
        let open = TrenchDetector.confidence(nearBank: 1, farBank: 1, elongation: 3, rise: 0)
        let walled = TrenchDetector.confidence(
            nearBank: 1, farBank: 1, elongation: 3, rise: TrenchDetector.riseAllowed + TrenchDetector.riseSpan)
        #expect(abs(open - 1) < 1e-5)
        #expect(walled == 0)
    }
}

@Suite("Trench focus")
struct TrenchFocusTests {
    func detection(_ confidence: Float, column: Int = 0) -> TrenchDetection {
        var region = TrenchRegion()
        region.insert(column: column, row: 0)
        return TrenchDetection(confidence: confidence, width: 1, length: 3, depth: 1, outline: [], region: region)
    }

    func focused() -> TrenchFocus {
        var focus = TrenchFocus()
        for _ in 0..<TrenchFocus.holdCount { focus.update(detection(0.9)) }
        return focus
    }

    @Test func aTrenchMustHoldBeforeTheCaptureKeepsToIt() {
        var focus = TrenchFocus()
        for _ in 1..<TrenchFocus.holdCount {
            focus.update(detection(0.9))
            #expect(focus.state != .focused)
            #expect(focus.captureRegion == nil)
        }
        focus.update(detection(0.9))
        #expect(focus.state == .focused)
        #expect(focus.captureRegion != nil)
    }

    @Test func aDoubtfulFindKeepsEverythingUntilThePersonAcceptsIt() {
        var focus = TrenchFocus()
        for _ in 0..<10 { focus.update(detection(0.5)) }
        #expect(focus.state == .unsure)
        #expect(focus.captureRegion == nil)
        focus.acceptCandidate()
        #expect(focus.state == .focused)
        #expect(focus.captureRegion != nil)
    }

    @Test func acceptingNeedsACandidate() {
        var focus = TrenchFocus()
        focus.acceptCandidate()
        #expect(focus.state == .searching)
    }

    @Test func aFewMissedSearchesDoNotDropTheFocus() {
        var focus = focused()
        for _ in 1..<TrenchFocus.releaseCount { focus.update(nil) }
        #expect(focus.state == .focused)
        focus.update(detection(0.9))
        for _ in 1..<TrenchFocus.releaseCount { focus.update(nil) }
        #expect(focus.state == .focused)
    }

    @Test func losingTheTrenchKeepsEverythingAgain() {
        var focus = focused()
        for _ in 0..<TrenchFocus.releaseCount { focus.update(nil) }
        #expect(focus.state == .searching)
        #expect(focus.captureRegion == nil)
        #expect(focus.detection == nil)
    }

    @Test func theRegionGrowsAsTheTrenchIsFollowed() throws {
        var focus = focused()
        focus.update(detection(0.9, column: 40))
        let region = try #require(focus.captureRegion)
        #expect(region.contains([0.05, 0, 0.05]))
        #expect(region.contains([4.05, 0, 0.05]))
    }

    @Test func keepingEverythingHoldsUntilDetectionIsTurnedBackOn() {
        var focus = focused()
        focus.recordEverything()
        #expect(focus.state == .off)
        #expect(focus.captureRegion == nil)
        for _ in 0..<5 { focus.update(detection(0.9)) }
        #expect(focus.state == .off)
        focus.resume()
        #expect(focus.state == .searching)
    }
}

@Suite("Focused export")
struct FocusedExportTests {
    @Test func theExportKeepsOnlyWhatIsOverTheRegion() throws {
        var cloud = VoxelAccumulator(voxelSize: 0.01)
        cloud.insert([
            ColoredPoint(position: [0.05, 0, 0.05], color: [1, 2, 3]),
            ColoredPoint(position: [5, 0, 5], color: [4, 5, 6]),
        ])
        var region = TrenchRegion()
        region.insert(column: 0, row: 0)
        #expect(cloud.count(in: region) == 1)
        let focused = String(decoding: try cloud.ply(keeping: region).prefix(200), as: UTF8.self)
        let whole = String(decoding: try cloud.ply().prefix(200), as: UTF8.self)
        #expect(focused.contains("element vertex 1"))
        #expect(whole.contains("element vertex 2"))
    }
}
