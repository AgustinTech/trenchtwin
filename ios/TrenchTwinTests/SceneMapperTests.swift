import Foundation
import RealityKit
import Testing
import TrenchTwinKit
import simd

@testable import TrenchTwin

/// A 10 m trench heading 17° east of x, frame origin at its middle (as the engine writes it).
func analysisJSON(heading: Double = 0.3) -> Data {
    let u = [cos(heading), sin(heading), 0.0]
    let v = [-sin(heading), cos(heading), 0.0]
    let origin = [100.0, 50.0, 2.0]
    // U1 sits at station 2.5, i.e. 2.5 m before the middle along u.
    let pipe = (0..<3).map { origin[$0] - 2.5 * u[$0] - 1.2 * [0, 0, 1.0][$0] }
    let json = """
        {"version":"0.2.0",
         "frame":{"origin_local":\(origin),"u":\(u),"v":\(v),"w":[0,0,1]},
         "geometry":{"length":10,"width_top":1.2,"width_bottom":1.0,"depth_mean":1.5,"depth_min":1.4,
           "depth_max":1.6,"volume":16.5,"floor_slope_pct":0.1,"floor_roughness":0.01,
           "wall_angle_left_deg":88,"wall_angle_right_deg":89,"floor_coverage":1,
           "outline_local":[],"profile":{"stations":[0,10],"ground_z":[2,2],"floor_z":[0.5,0.5],
           "depth":[1.5,1.5],"width_top":[1.2,1.2],"width_bottom":[1,1]},"sections":[]},
         "utilities":[{"id":"U1","kind":"pipe","axis_point_local":\(pipe),"direction":\(u),
           "radius":0.05,"diameter_mm":100,"cover":1.1,"station":2.5,"crossing_angle_deg":0,
           "visible_length":4,"inliers":100,"rmse":0.002,"confidence":0.9}],
         "qa":[],"status":"pass","warnings":[]}
        """
    return Data(json.utf8)
}

@Suite("Scene mapping")
struct SceneMapperTests {
    let analysis = try! TrenchTwinJSON.decoder.decode(Analysis.self, from: analysisJSON())

    @Test func trenchAxisRunsAlongSceneX() {
        let mapper = SceneMapper(analysis: analysis)
        let u = mapper.sceneDirection(SIMD3(analysis.frame.u))
        #expect(simd_distance(u, [1, 0, 0]) < 1e-5)
        #expect(simd_distance(mapper.sceneDirection([0, 0, 1]), [0, 1, 0]) < 1e-5)
    }

    @Test func stationsCountFromTheStartWhileTheOriginIsTheMiddle() {
        let mapper = SceneMapper(analysis: analysis)
        // Station 0 is the start of the trench: half a length before the scene origin.
        let start = mapper.scene(SceneMapper.local(analysis: analysis, station: 0))
        let end = mapper.scene(SceneMapper.local(analysis: analysis, station: 10))
        #expect(abs(start.x + 5) < 1e-4)
        #expect(abs(end.x - 5) < 1e-4)
        // The pipe's reported station agrees with where its axis point lands.
        let pipe = analysis.utilities[0]
        let x = mapper.scene(SIMD3(pipe.axisPointLocal)).x
        #expect(abs(Double(x) - (pipe.station - 5)) < 1e-4)
    }

    @Test func mappingKeepsHandedness() {
        let mapper = SceneMapper(analysis: analysis)
        let f = analysis.frame
        let u = mapper.sceneDirection(SIMD3(f.u))
        let v = mapper.sceneDirection(SIMD3(f.v))
        let w = mapper.sceneDirection(SIMD3(f.w))
        // The engine's frame has u × v = w; a rotation must keep that.
        #expect(simd_distance(simd_cross(u, v), w) < 1e-5)
    }

    @Test func groundAtTheOriginSitsHalfADepthAboveTheSceneCentre() {
        let mapper = SceneMapper(analysis: analysis)
        let p = mapper.scene(SIMD3(analysis.frame.originLocal))
        #expect(abs(p.y - 0.75) < 1e-5)
    }
}

@Suite("Camera motion")
struct OrbitCameraTests {
    @Test func springSettlesWithoutOvershoot() {
        var spring = SpringValue(0)
        spring.goal = 1
        var maxValue = 0.0
        for _ in 0..<240 {
            spring.step(1.0 / 120, response: OrbitCamera.response)
            maxValue = max(maxValue, spring.value)
        }
        #expect(maxValue <= 1 + 1e-9)
        #expect(spring.isSettled)
    }

    @Test func springIsFrameRateIndependent() {
        var fast = SpringValue(0)
        var slow = SpringValue(0)
        fast.goal = 1
        slow.goal = 1
        for _ in 0..<30 { fast.step(1.0 / 120, response: 0.45) }
        for _ in 0..<15 { slow.step(1.0 / 60, response: 0.45) }
        #expect(abs(fast.value - slow.value) < 1e-9)
    }

    @Test func interruptingKeepsPositionAndVelocity() {
        var spring = SpringValue(0)
        spring.goal = 1
        for _ in 0..<10 { spring.step(1.0 / 120, response: 0.45) }
        let (value, velocity) = (spring.value, spring.velocity)
        spring.goal = -1
        #expect(spring.value == value)
        #expect(spring.velocity == velocity)
    }

    @Test func pitchStaysAboveTheGround() {
        var camera = OrbitCamera(length: 10, width: 1.2, depth: 1.6, aspect: 1)
        camera.drag(by: CGSize(width: 0, height: -10_000), viewHeight: 360)
        #expect(camera.pitch.value >= OrbitCamera.pitchRange.lowerBound)
        camera.drag(by: CGSize(width: 0, height: 10_000), viewHeight: 360)
        #expect(camera.pitch.value <= OrbitCamera.pitchRange.upperBound)
    }

    @Test func resetTakesTheShortWayRound() {
        var camera = OrbitCamera(length: 10, width: 1.2, depth: 1.6, aspect: 1)
        let home = camera.home.yaw
        camera.yaw.snap(home + 4 * .pi + 0.3)  // two full turns and a bit
        camera.reset(animated: false)
        #expect(abs(camera.yaw.value - (home + 4 * .pi)) < 1e-9)
    }

    @Test func wholeTrenchFitsTheOpeningView() {
        // A narrower view needs a farther camera.
        let wide = OrbitCamera(length: 10, width: 1.2, depth: 1.6, aspect: 1.2)
        let narrow = OrbitCamera(length: 10, width: 1.2, depth: 1.6, aspect: 0.45)
        #expect(narrow.distance.value > wide.distance.value)
    }

    @Test func growingTheViewReframesAndKeepsTheUsersZoom() {
        var camera = OrbitCamera(length: 10, width: 1.2, depth: 1.6, aspect: 1)
        camera.zoom(scale: 2, from: camera.distance.value)  // halfway in
        let zoom = camera.distance.goal / camera.home.distance
        camera.refit(aspect: 0.45, animated: false)
        let tall = OrbitCamera(length: 10, width: 1.2, depth: 1.6, aspect: 0.45)
        #expect(abs(camera.home.distance - tall.home.distance) < 1e-9)
        #expect(abs(camera.distance.value / camera.home.distance - zoom) < 1e-9)
    }

    @Test func animatedRefitMovesTheGoalNotThePosition() {
        var camera = OrbitCamera(length: 10, width: 1.2, depth: 1.6, aspect: 1)
        let before = camera.distance.value
        camera.refit(aspect: 0.45, animated: true)
        #expect(camera.distance.value == before)
        #expect(camera.distance.goal > before)
    }
}

@Suite("Server address and links")
struct ScanStoreParsingTests {
    @Test(arguments: [
        ("192.168.1.20:8000", "http://192.168.1.20:8000"),
        ("http://mac.local:8000", "http://mac.local:8000"),
        ("  https://trench.example  ", "https://trench.example"),
    ])
    func acceptsAddresses(input: String, expected: String) {
        #expect(ScanStore.parseServerURL(input)?.absoluteString == expected)
    }

    @Test(arguments: ["", "ftp://mac.local", "http://", "not a url at all"])
    func rejectsOthers(input: String) {
        #expect(ScanStore.parseServerURL(input) == nil)
    }

    @Test func deepLinkNeedsAValidID() {
        #expect(ScanStore.scanID(fromDeepLink: URL(string: "trenchtwin://scan/0123456789")!) == "0123456789")
        #expect(ScanStore.scanID(fromDeepLink: URL(string: "trenchtwin://scan/..%2Fetc")!) == nil)
        #expect(ScanStore.scanID(fromDeepLink: URL(string: "https://scan/0123456789")!) == nil)
    }
}

@Suite("Feedback when an analysis ends")
@MainActor
struct ScanStoreFeedbackTests {
    func scan(_ status: String) throws -> Scan {
        let json = #"{"id":"0123456789","name":"T","created_at":"2026-11-12T08:00:00Z","status":"\#(status)"}"#
        return try TrenchTwinJSON.decoder.decode(Scan.self, from: Data(json.utf8))
    }

    /// The list plays a success haptic for one and an error haptic for the other.
    @Test func aFailedAnalysisIsNotASuccess() throws {
        let store = ScanStore(serverURL: "")
        store.receive(try scan("processing"))
        store.receive(try scan("failed"))
        #expect(store.finishedCount == 0)
        #expect(store.failedCount == 1)
        store.receive(try scan("done"))
        #expect(store.finishedCount == 1)
        #expect(store.failedCount == 1)
    }
}

@Suite("Point cloud in the scene")
@MainActor
struct TrenchScenePointsTests {
    /// A TTP1 buffer holding `positions` (local coordinates), all labelled floor.
    private func buffer(_ positions: [SIMD3<Float>]) throws -> PointBuffer {
        var data = Data()
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        [PointBuffer.magic, UInt32(positions.count), 0, 0].forEach(u32)
        for p in positions { for c in [p.x, p.y, p.z] { u32(c.bitPattern) } }
        data.append(contentsOf: [UInt8](repeating: PointLabel.floor.rawValue, count: positions.count))
        return try PointBuffer(data: data)
    }

    @Test func pointsThatArriveBeforeTheSceneIsBuiltStillLandOnTheTrench() async throws {
        let analysis = try TrenchTwinJSON.decoder.decode(Analysis.self, from: analysisJSON())
        // The full-screen view already has its points when it appears, so they can load first.
        let scene = TrenchScene()
        let origin = SIMD3<Float>(Float(analysis.frame.originLocal[0]), Float(analysis.frame.originLocal[1]), 2)
        await scene.loadPoints(try buffer([origin]), analysis: analysis)
        let centre = scene.model.visualBounds(relativeTo: nil).center
        #expect(simd_distance(centre, [0, 0.75, 0]) < 0.05)
    }

    @Test func draggingTurnsTheCameraOnTheNextFrame() throws {
        let analysis = try TrenchTwinJSON.decoder.decode(Analysis.self, from: analysisJSON())
        let scene = TrenchScene()
        scene.build(analysis: analysis, aspect: 1)
        let camera = try #require(scene.root.children.first { $0 is PerspectiveCamera })
        scene.tick(1.0 / 60)
        let before = camera.position(relativeTo: nil)
        // Direct manipulation: the finger moves the camera with no spring in between.
        scene.orbit.drag(by: CGSize(width: 120, height: 0), viewHeight: 360)
        scene.tick(1.0 / 60)
        #expect(simd_distance(camera.position(relativeTo: nil), before) > 0.5)
    }
}
