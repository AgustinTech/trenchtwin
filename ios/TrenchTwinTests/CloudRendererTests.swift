import Metal
import RealityKit
import Testing
import simd

@testable import TrenchTwin

/// Renders real frames on the GPU over a mid-grey "camera image" and reads the pixels back.
@Suite("Point cloud rendering")
struct CloudRendererTests {
    static let width = 160
    static let height = 120
    static let grey: UInt8 = 128

    /// Camera at the origin looking down -z, 60° vertical field of view.
    static let projection: simd_float4x4 = {
        let f = 1 / tan(Float.pi / 6)
        let aspect = Float(width) / Float(height)
        let near: Float = 0.05
        let far: Float = 100
        return simd_float4x4(
            columns: (
                [f / aspect, 0, 0, 0], [0, f, 0, 0], [0, 0, far / (near - far), -1],
                [0, 0, far * near / (near - far), 0]
            ))
    }()

    /// Where a camera-space point lands in the image (pixels, top-left origin).
    static func pixel(of p: SIMD3<Float>) -> (x: Int, y: Int) {
        let clip = projection * SIMD4(p, 1)
        let ndc = SIMD2(clip.x, clip.y) / clip.w
        return (Int((ndc.x + 1) / 2 * Float(width)), Int((1 - ndc.y) / 2 * Float(height)))
    }

    struct Frame {
        var pixels: [SIMD4<UInt8>]  // BGRA

        /// The brightest red channel within 2 pixels of `at`: red separates white from cyan.
        func red(near at: (x: Int, y: Int)) -> UInt8 {
            var best: UInt8 = 0
            for y in max(at.y - 2, 0)...min(at.y + 2, CloudRendererTests.height - 1) {
                for x in max(at.x - 2, 0)...min(at.x + 2, CloudRendererTests.width - 1) {
                    best = max(best, pixels[y * CloudRendererTests.width + x].z)
                }
            }
            return best
        }

        func at(_ x: Int, _ y: Int) -> SIMD4<UInt8> { pixels[y * CloudRendererTests.width + x] }
    }

    @Test func shadersCompile() throws {
        _ = try CloudRenderer.library.get()
    }

    func makeRenderer() throws -> CloudRenderer {
        let renderer = try #require(CloudRenderer(capacity: 1000))
        renderer.setCamera(matrix_identity_float4x4)
        return renderer
    }

    func add(_ renderer: CloudRenderer, _ points: [SIMD3<Float>], observations: [UInt16], at time: TimeInterval) {
        let start = renderer.count
        renderer.apply(
            CloudDelta(
                start: start, added: points, touched: points.indices.map { Int32(start + $0) },
                observations: observations),
            now: time)
    }

    func render(_ renderer: CloudRenderer, at time: TimeInterval) throws -> Frame {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let commands = try #require(queue.makeCommandBuffer())
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: Self.width, height: Self.height, mipmapped: false)
        descriptor.usage = [.renderTarget, .shaderRead]
        descriptor.storageMode = .private
        let source = try #require(device.makeTexture(descriptor: descriptor))
        let target = try #require(device.makeTexture(descriptor: descriptor))

        let clear = MTLRenderPassDescriptor()
        clear.colorAttachments[0].texture = source
        clear.colorAttachments[0].loadAction = .clear
        clear.colorAttachments[0].clearColor = MTLClearColor(red: 0.5, green: 0.5, blue: 0.5, alpha: 1)
        clear.colorAttachments[0].storeAction = .store
        try #require(commands.makeRenderCommandEncoder(descriptor: clear)).endEncoding()

        renderer.draw(
            ARView.PostProcessContext(device, commands, source, source, target, Self.projection, time), now: time)

        let bytesPerRow = Self.width * 4
        let readback = try #require(device.makeBuffer(length: bytesPerRow * Self.height, options: .storageModeShared))
        let blit = try #require(commands.makeBlitCommandEncoder())
        blit.copy(
            from: target, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(),
            sourceSize: MTLSize(width: Self.width, height: Self.height, depth: 1), to: readback,
            destinationOffset: 0, destinationBytesPerRow: bytesPerRow, destinationBytesPerImage: bytesPerRow * Self.height)
        blit.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        #expect(commands.status == .completed)
        let start = readback.contents().assumingMemoryBound(to: SIMD4<UInt8>.self)
        return Frame(pixels: Array(UnsafeBufferPointer(start: start, count: Self.width * Self.height)))
    }

    @Test func pointsLandWhereTheCameraSeesThemAndNothingElseChanges() throws {
        let renderer = try makeRenderer()
        let right: SIMD3<Float> = [0.3, 0, -1]
        let up: SIMD3<Float> = [0, 0.3, -1]
        add(renderer, [right, up], observations: [1, 1], at: 10)
        let frame = try render(renderer, at: 11)

        for p in [right, up] {
            let at = Self.pixel(of: p)
            let colour = frame.at(at.x, at.y)
            #expect(colour.x > 170 && colour.z < 110, "fresh points are cyan: \(colour) at \(at)")
        }
        // Up in the world is up on screen: the point above the centre is in the top half.
        #expect(Self.pixel(of: up).y < Self.height / 2 - 10)
        #expect(Self.pixel(of: right).x > Self.width / 2 + 10)
        // Away from the points, the camera image is copied untouched while not recording.
        for (x, y) in [(5, 5), (Self.width / 2, Self.height / 2), (Self.width - 5, Self.height - 5)] {
            let c = frame.at(x, y)
            #expect(abs(Int(c.x) - Int(Self.grey)) <= 1 && abs(Int(c.z) - Int(Self.grey)) <= 1, "\(c)")
        }
    }

    @Test func theCameraPoseDecidesWhatIsInView() throws {
        let renderer = try makeRenderer()
        // Standing at x = 1, turned 90° left: looking down -x, at the world origin.
        renderer.setCamera(
            simd_float4x4(columns: ([0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 1])))
        add(renderer, [[0, 0, 0], [1, 0, -1]], observations: [1, 1], at: 10)
        let frame = try render(renderer, at: 11)
        let centre = frame.at(Self.width / 2, Self.height / 2)
        #expect(centre.x > 170 && centre.z < 110, "the origin is straight ahead: \(centre)")
        // The other point is beside the camera, out of view: only the centre changed.
        let lit = frame.pixels.filter { abs(Int($0.x) - Int(Self.grey)) > 1 }.count
        #expect(lit > 0 && lit <= 16, "\(lit) pixels lit")
    }

    @Test func pointsSeenOftenAreWhiterThanPointsSeenOnce() throws {
        let renderer = try makeRenderer()
        let once: SIMD3<Float> = [-0.3, 0, -1]
        let often: SIMD3<Float> = [0.3, 0, -1]
        add(renderer, [once, often], observations: [1, 12], at: 10)
        let frame = try render(renderer, at: 11)
        #expect(Int(frame.red(near: Self.pixel(of: often))) > Int(frame.red(near: Self.pixel(of: once))) + 80)
    }

    @Test func pointsFadeInWhenTheyAppear() throws {
        let renderer = try makeRenderer()
        add(renderer, [[0, 0, -1]], observations: [1], at: 10)
        let new = try render(renderer, at: 10).at(Self.width / 2, Self.height / 2)
        #expect(abs(Int(new.x) - Int(Self.grey)) <= 1, "invisible on its first frame: \(new)")
    }

    /// Points just measured glow white, then cool to their colour within a second: the eye
    /// sees where the scan is adding points right now. A cyan point seen once is darker in red
    /// than the grey image, so only a glowing one lifts the red near it above the grey.
    @Test func pointsJustMeasuredGlowThenCool() throws {
        let renderer = try makeRenderer()
        let earlier: SIMD3<Float> = [0.3, 0, -1]
        let now: SIMD3<Float> = [-0.3, 0, -1]
        add(renderer, [earlier], observations: [1], at: 10)
        add(renderer, [now], observations: [1], at: 11.8)
        let frame = try render(renderer, at: 12)
        #expect(Int(frame.red(near: Self.pixel(of: now))) > Int(Self.grey) + 12)
        #expect(Int(frame.red(near: Self.pixel(of: earlier))) <= Int(Self.grey) + 2)
        let later = try render(renderer, at: 13.5)
        #expect(Int(later.red(near: Self.pixel(of: now))) <= Int(Self.grey) + 2)
    }

    /// Recording, the points around where the camera points stand out and the rest step back,
    /// as the lines do; before recording they look alike.
    @Test func pointsAwayFromTheAimStepBackWhileRecording() throws {
        let renderer = try makeRenderer()
        renderer.setAnimatesWave(false)
        let near: SIMD3<Float> = [1, 0, -2]
        let away: SIMD3<Float> = [-1, 0, -2]  // as far from the camera, 2 m from the aim
        add(renderer, [near, away], observations: [12, 12], at: 0)
        renderer.setAim(near)
        let before = try render(renderer, at: 1)
        let gap = Int(before.red(near: Self.pixel(of: near))) - Int(before.red(near: Self.pixel(of: away)))
        #expect(abs(gap) < 6, "\(gap)")
        renderer.setRecording(true)
        let frame = try run(renderer, from: 1, seconds: 1)
        #expect(Int(frame.red(near: Self.pixel(of: near))) > Int(frame.red(near: Self.pixel(of: away))) + 30)
    }

    /// Two equal points, one where the wave front is and one it hasn't reached.
    func waveFrame(animates: Bool) throws -> (Frame, reached: (x: Int, y: Int), ahead: (x: Int, y: Int)) {
        let renderer = try makeRenderer()
        renderer.setAnimatesWave(animates)
        let aim: SIMD3<Float> = [0, 0, -2]
        let reached = aim + [0.8, 0, 0]  // the front is 0.8 m out after 0.5 s
        let ahead = aim + [-1.0, 0, 0]
        add(renderer, [reached, ahead], observations: [1, 1], at: 0)
        renderer.setAim(aim)
        renderer.setRecording(true)
        _ = try render(renderer, at: 10)  // the wave leaves now
        let frame = try render(renderer, at: 10.5)
        return (frame, Self.pixel(of: reached), Self.pixel(of: ahead))
    }

    @Test func theWaveLightsPointsAtItsFront() throws {
        let (frame, reached, ahead) = try waveFrame(animates: true)
        #expect(Int(frame.red(near: reached)) > Int(frame.red(near: ahead)) + 60)
        // Recording, the camera image steps back so the points stand out.
        #expect(frame.at(Self.width / 2, 5).x < Self.grey - 10)
    }

    @Test func reduceMotionStopsTheWave() throws {
        let (frame, reached, ahead) = try waveFrame(animates: false)
        #expect(abs(Int(frame.red(near: reached)) - Int(frame.red(near: ahead))) < 12)
    }

    /// A full capture draws in one frame, and a delta past the end is dropped, not written
    /// out of bounds. The Simulator's GPU says nothing about an iPhone's frame rate.
    @Test func aFullCaptureStillDraws() throws {
        let capacity = FrameReceiver.capacity
        let renderer = try #require(CloudRenderer(capacity: capacity))
        renderer.setCamera(matrix_identity_float4x4)
        // A 1000 x 1000 grid, 1 cm apart, a metre ahead.
        let points = (0..<capacity).map { i in
            SIMD3<Float>(Float(i % 1000) * 0.01 - 5, Float(i / 1000) * 0.01 - 5, -1)
        }
        add(renderer, points, observations: Array(repeating: 1, count: capacity), at: 0)
        #expect(renderer.count == capacity)
        add(renderer, [[0, 0, -1]], observations: [1], at: 0)
        #expect(renderer.count == capacity)

        let clock = ContinuousClock()
        let start = clock.now
        let frame = try render(renderer, at: 1)
        #expect(clock.now - start < .seconds(2))
        let centre = frame.at(Self.width / 2, Self.height / 2)
        #expect(centre.x > 170, "the grid covers the centre: \(centre)")
    }

    @Test func aDeltaFromBeforeAResetIsDropped() throws {
        let renderer = try makeRenderer()
        add(renderer, [[0, 0, -1], [0.1, 0, -1]], observations: [1, 1], at: 0)
        renderer.reset()
        #expect(renderer.count == 0)
        renderer.apply(CloudDelta(start: 2, added: [[0, 0, -1]], touched: [2], observations: [1]), now: 0)
        #expect(renderer.count == 0)
        add(renderer, [[0, 0, -1]], observations: [1], at: 0)
        #expect(renderer.count == 1)
    }

    // MARK: Wireframe

    /// A rectangle facing the camera at depth `z`, as two triangles sharing a diagonal.
    static func rectangle(x: ClosedRange<Float>, y: ClosedRange<Float>, z: Float) -> SurfacePatch {
        SurfacePatch(
            id: UUID(), transform: matrix_identity_float4x4,
            vertices: [[x.lowerBound, y.lowerBound, z], [x.upperBound, y.lowerBound, z],
                       [x.lowerBound, y.upperBound, z], [x.upperBound, y.upperBound, z]],
            indices: [0, 1, 2, 2, 1, 3])
    }

    /// Frames at 60 Hz from `start` for `seconds`; returns the last.
    func run(_ renderer: CloudRenderer, from start: TimeInterval, seconds: TimeInterval) throws -> Frame {
        var frame = try render(renderer, at: start)
        for i in 1...max(Int(seconds * 60), 1) {
            frame = try render(renderer, at: start + Double(i) / 60)
        }
        return frame
    }

    func brightness(_ c: SIMD4<UInt8>) -> Int { (Int(c.x) + Int(c.y) + Int(c.z)) / 3 }

    @Test func edgesAreListedOnceEach() {
        let edges = CloudRenderer.edges(of: [0, 1, 2, 2, 1, 3])
        #expect(edges.count == 5)
        #expect(Set(edges.map { [$0.x, $0.y] }) == [[0, 1], [1, 2], [0, 2], [1, 3], [2, 3]])
    }

    /// Lines run along the edges, glowing cyan around where the camera points, and the inside
    /// of each triangle stays clear.
    @Test func linesTraceTheEdgesOfTheSurface() throws {
        let renderer = try makeRenderer()
        renderer.setRecording(true)
        renderer.setAim([0, 0, -1])
        renderer.setPatch(Self.rectangle(x: -0.3...0.3, y: -0.3...0.3, z: -1), now: 0)
        let frame = try run(renderer, from: 0, seconds: 0.5)

        let background = frame.at(5, 5)
        let edge = Self.pixel(of: [-0.3, 0, -1])
        let lit = (0..<5).map { frame.at(edge.x - 2 + $0, edge.y) }.max { brightness($0) < brightness($1) }!
        #expect(brightness(lit) > brightness(background) + 40, "\(lit) vs \(background)")
        #expect(Int(lit.x) > Int(lit.z) + 40, "lines in focus are cyan: \(lit)")
        let inside = Self.pixel(of: [-0.12, -0.12, -1])
        #expect(abs(brightness(frame.at(inside.x, inside.y)) - brightness(background)) <= 2)
    }

    /// Only the surface around the aim is in focus; covered surface elsewhere stays quiet, so
    /// the view never fills with glowing mesh.
    @Test func linesAwayFromTheAimAreQuiet() throws {
        let renderer = try makeRenderer()
        renderer.setRecording(true)
        renderer.setAim([0, 0, -1])
        renderer.setPatch(Self.rectangle(x: -0.3...0.3, y: -0.3...0.3, z: -1), now: 0)
        renderer.setPatch(Self.rectangle(x: 1.0...1.6, y: -0.3...0.3, z: -2.5), now: 0)
        let frame = try run(renderer, from: 0, seconds: 0.5)

        func brightest(_ p: SIMD3<Float>) -> SIMD4<UInt8> {
            let at = Self.pixel(of: p)
            return (-2...2).map { frame.at(at.x + $0, at.y) }.max { brightness($0) < brightness($1) }!
        }
        let near = brightest([-0.3, 0.1, -1])
        let away = brightest([1.0, 0.1, -2.5])
        let background = brightness(frame.at(5, 5))
        #expect(brightness(away) > background + 10, "still visible: \(away)")
        #expect(brightness(near) > brightness(away) + 30, "\(near) vs \(away)")
        #expect(Int(near.x) - Int(near.z) > Int(away.x) - Int(away.z) + 30, "only the focus is cyan")
    }

    @Test func newPiecesFadeIn() throws {
        let renderer = try makeRenderer()
        renderer.setRecording(true)
        renderer.setPatch(Self.rectangle(x: -0.3...0.3, y: -0.3...0.3, z: -1), now: 10)
        let frame = try render(renderer, at: 10)
        let edge = Self.pixel(of: [-0.3, 0, -1])
        #expect(abs(brightness(frame.at(edge.x, edge.y)) - brightness(frame.at(5, 5))) <= 2)
    }

    /// The wireframe reads as a surface: a line behind a nearer piece is hidden, and shows
    /// again beside it.
    @Test func linesBehindASurfaceAreHidden() throws {
        let renderer = try makeRenderer()
        renderer.setRecording(true)
        renderer.setPatch(Self.rectangle(x: -0.3...0.3, y: -0.3...0.3, z: -1), now: 0)
        renderer.setPatch(Self.rectangle(x: -1.2...1.2, y: -0.1...0.1, z: -2), now: 0)
        let frame = try run(renderer, from: 0, seconds: 0.5)
        let background = brightness(frame.at(5, 5))

        func peak(_ p: SIMD3<Float>) -> Int {
            let at = Self.pixel(of: p)
            return (-2...2).map { brightness(frame.at(at.x, at.y + $0)) }.max()!
        }
        #expect(peak([0.4, 0.1, -2]) <= background + 3, "hidden behind the near piece")
        #expect(peak([1.0, 0.1, -2]) > background + 15, "visible beside it")
    }

    /// Points measured earlier don't shine through a surface that is now in front of them.
    @Test func pointsBehindASurfaceAreHidden() throws {
        let renderer = try makeRenderer()
        renderer.setRecording(true)
        renderer.setPatch(Self.rectangle(x: -0.3...0.3, y: -0.3...0.3, z: -1), now: 0)
        let hidden: SIMD3<Float> = [0.1, 0.1, -2]
        let beside: SIMD3<Float> = [1.0, 0, -2]
        add(renderer, [hidden, beside], observations: [1, 1], at: 0)
        let frame = try run(renderer, from: 0, seconds: 0.5)
        let background = Int(frame.at(5, 5).x)
        let h = Self.pixel(of: hidden)
        let v = Self.pixel(of: beside)
        #expect(abs(Int(frame.at(h.x, h.y).x) - background) <= 3, "\(frame.at(h.x, h.y))")
        #expect(Int(frame.at(v.x, v.y).x) > background + 40, "\(frame.at(v.x, v.y))")
    }

    @Test func piecesAreKeptOnlyWhileRecording() throws {
        let renderer = try makeRenderer()
        let piece = Self.rectangle(x: -0.3...0.3, y: -0.3...0.3, z: -1)
        renderer.setPatch(piece)
        #expect(renderer.patchCount == 0)
        renderer.setRecording(true)
        renderer.setPatch(piece)
        renderer.setPatch(piece)  // refined: replaced, not added
        #expect(renderer.patchCount == 1)
        renderer.removePatches([piece.id])
        #expect(renderer.patchCount == 0)
        renderer.setPatch(piece)
        renderer.reset()
        #expect(renderer.patchCount == 0)
    }

    @Test func depthConventionIsReadFromTheProjection() {
        #expect(!CloudRenderer.hasReversedDepth(Self.projection))
        // Same field of view with near at depth 1 and far at 0.
        var reversed = Self.projection
        reversed.columns.2.z = 0.05 / (100 - 0.05)
        reversed.columns.3.z = 100 * 0.05 / (100 - 0.05)
        #expect(CloudRenderer.hasReversedDepth(reversed))
    }

    // MARK: Finishing sweep

    /// Stopping sends one wide sweep over the whole capture, from where the camera pointed.
    func finishFrame(animates: Bool) throws -> (Frame, far: (x: Int, y: Int)) {
        let renderer = try makeRenderer()
        renderer.setAnimatesWave(animates)
        let aim: SIMD3<Float> = [0, 0, -2]
        let far: SIMD3<Float> = [-2.5, 0, -4]  // 3.2 m from the aim
        add(renderer, [aim, far], observations: [1, 1], at: 0)
        renderer.setAim(aim)
        renderer.setRecording(true, now: 0)
        _ = try render(renderer, at: 1)
        renderer.setRecording(false, now: 2)
        let frame = try render(renderer, at: 2 + 3.2 / Double(CloudRenderer.finishWave.speed))
        return (frame, Self.pixel(of: far))
    }

    @Test func stoppingSweepsOverEverything() throws {
        let (swept, far) = try finishFrame(animates: true)
        let (still, _) = try finishFrame(animates: false)
        #expect(Int(swept.red(near: far)) > Int(still.red(near: far)) + 60)
    }
}

