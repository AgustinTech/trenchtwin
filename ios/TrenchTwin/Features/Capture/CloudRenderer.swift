import Metal
import RealityKit
import Synchronization
import simd

/// Points the cloud gained or refined since the previous delta, in the cloud's own order.
nonisolated struct CloudDelta: Sendable {
    /// Index of the first new point; new points follow the ones already sent.
    var start: Int
    var added: [SIMD3<Float>]
    /// Every point created or refined, with its observation count afterwards.
    var touched: [Int32]
    var observations: [UInt16]
}

/// How present each piece of the coverage wireframe is: a new piece fades in instead of popping
/// on, a piece ARKit is refining right now is a little brighter, and once the camera moves on it
/// settles to a calm level. The spotlight around where the camera points is in the shader.
nonisolated enum CoverageGlow {
    /// A refinement keeps a piece lit for this long. ARKit refines a piece in view at most
    /// every `FrameReceiver.patchInterval`, so it stays lit between refinements.
    static let hold: TimeInterval = FrameReceiver.patchInterval * 1.6
    /// Time constants for lighting up and for settling, in seconds.
    static let rise: TimeInterval = 0.12
    static let fall: TimeInterval = 0.6
    /// Opacity of covered surfaces the camera has moved away from. Matches `settledOpacity`
    /// in the shader.
    static let settled: Float = 0.3

    static func target(sinceRefined: TimeInterval) -> Float {
        sinceRefined < hold ? 1 : settled
    }

    /// One frame of exponential smoothing toward `target`; never overshoots.
    static func step(_ current: Float, toward target: Float, dt: TimeInterval) -> Float {
        let tau = target > current ? rise : fall
        return target + (current - target) * Float(exp(-dt / tau))
    }
}

/// Draws the capture over the camera image: the surface ARKit reconstructs as a fine
/// wireframe, and the points that will be uploaded. It runs as RealityKit's post-process step,
/// inside the frame RealityKit renders, so both stay pinned to the video.
///
/// Points are coloured by how often each has been measured: cyan when seen once, white once
/// solid. Sweeping a surface again turns it white, which is what a good capture needs. Wireframe
/// lines are hairlines at any distance, glow cyan in a soft spotlight around where the camera
/// points, and stay a quiet white elsewhere. Lines and points behind a nearer surface are
/// hidden, so the capture reads as surfaces, not a tangle. While recording, a scan wave runs out
/// from where the camera points and the camera image steps back; stopping sends one last sweep
/// over everything captured.
nonisolated final class CloudRenderer: Sendable {
    /// Matches `CloudUniforms` in `PointCloudShader`.
    struct Uniforms {
        var viewProjection: simd_float4x4
        /// xyz: camera position; w: now, in seconds.
        var camera: SIMD4<Float>
        /// xyz: where the current wave started; w: its age in seconds, negative when none.
        var wave: SIMD4<Float>
        var waveShape: SIMD4<Float>
        /// x: focal length in pixels; y: how far the camera image is dimmed, 0...1;
        /// z: half the width of a wireframe line, in pixels.
        var style: SIMD4<Float>
        /// xy: the target's size in pixels; z: pixels per pixel of a 3x phone screen.
        var screen: SIMD4<Float>
        /// xyz: where the centre of the view meets the surface; w: 1 when known.
        var aim: SIMD4<Float>
    }

    /// How a wave travels over the captured surface.
    struct WaveShape: Equatable {
        /// Metres per second.
        var speed: Float
        /// Metres; it fades out on the way.
        var reach: Float
        /// Metres: the sharp leading edge.
        var edge: Float
        /// Metres: the glow it leaves behind.
        var tail: Float

        var vector: SIMD4<Float> { SIMD4(speed, reach, edge, tail) }
    }

    /// While recording, from where the camera points.
    static let scanWave = WaveShape(speed: 1.6, reach: 3, edge: 0.04, tail: 0.3)
    /// When recording stops: one fast, wide sweep that seals the capture.
    static let finishWave = WaveShape(speed: 4.5, reach: 7, edge: 0.05, tail: 0.35)
    /// A new scan wave leaves this often while recording.
    static let wavePeriod: TimeInterval = 2.6
    /// Time constant for the camera image stepping back when recording starts, and returning.
    static let dimTime: TimeInterval = 0.3

    /// A hairline: about 0.6 pt on a 3x screen 852 pt tall (1.8 px of 2556), never under 1.2 px.
    static func lineHalfWidth(height: Int) -> Float {
        max(0.6, 0.9 * Float(height) / 2556)
    }

    /// Pipeline and depth states are immutable and safe to use from any thread.
    private struct Pipelines: @unchecked Sendable {
        let feed: any MTLRenderPipelineState
        let points: any MTLRenderPipelineState
        let meshDepth: any MTLRenderPipelineState
        let lines: any MTLRenderPipelineState
        let noDepth: any MTLDepthStencilState
        /// Per depth convention: index 0 when near is 0, 1 when near is 1 (reversed).
        let writeDepth: [any MTLDepthStencilState]
        let testDepth: [any MTLDepthStencilState]
    }

    /// `MTLBuffer` isn't marked `Sendable`. These references never change; the CPU writes the
    /// contents only under `state`'s lock, and the GPU only reads them.
    private struct Buffers: @unchecked Sendable {
        let points: any MTLBuffer
        let observations: any MTLBuffer
    }

    /// A piece of ARKit's surface in world coordinates. Its buffers are filled before it is
    /// shared and never written again; a refined piece gets new ones.
    private struct Mesh: @unchecked Sendable {
        let vertices: any MTLBuffer
        let triangles: any MTLBuffer
        let indexCount: Int
        let edges: any MTLBuffer
        let edgeCount: Int
        var refined: TimeInterval
        var opacity: Float
    }

    /// Depth for hiding lines behind nearer surfaces; it never leaves the GPU's tile memory.
    private struct DepthTarget: @unchecked Sendable {
        let texture: any MTLTexture
    }

    private struct Wave {
        var origin: SIMD3<Float>
        var start: TimeInterval
        var shape: WaveShape
    }

    private struct State {
        var count = 0
        var meshes: [UUID: Mesh] = [:]
        var cameraToWorld = matrix_identity_float4x4
        var aim: SIMD3<Float>?
        var wave: Wave?
        var isRecording = false
        var animatesWave = true
        var dim: Float = 0
        var lastDraw: TimeInterval?
        var pipelines: [UInt: Pipelines] = [:]
        var depth: DepthTarget?
    }

    /// Everything one frame needs, taken under the lock and encoded outside it.
    private struct Frame {
        let pipelines: Pipelines
        let depth: DepthTarget
        let uniforms: Uniforms
        let count: Int
        let meshes: [Mesh]
        let reversedDepth: Bool
    }

    /// The shaders, compiled once per launch.
    static let library: Result<any MTLLibrary, any Error> = Result {
        guard let device = MTLCreateSystemDefaultDevice() else { throw RendererError.noMetal }
        return try device.makeLibrary(source: PointCloudShader.source, options: nil)
    }

    enum RendererError: Error { case noMetal }

    let capacity: Int
    private let library: any MTLLibrary
    /// Times are kept relative to this, so they stay precise as `Float` on the GPU.
    private let epoch = ProcessInfo.processInfo.systemUptime
    private let buffers: Buffers
    private let state = Mutex(State())

    /// `nil` without Metal, or if the shaders don't compile.
    init?(capacity: Int = 1_000_000) {
        guard let library = try? Self.library.get(),
            let points = library.device.makeBuffer(
                length: capacity * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared),
            let observations = library.device.makeBuffer(
                length: capacity * MemoryLayout<UInt16>.stride, options: .storageModeShared)
        else { return nil }
        self.capacity = capacity
        self.library = library
        buffers = Buffers(points: points, observations: observations)
    }

    var count: Int { state.withLock { $0.count } }
    var patchCount: Int { state.withLock { $0.meshes.count } }

    // MARK: Inputs

    /// Called from the capture queue. The GPU may be drawing the previous frame meanwhile:
    /// new points land past what it draws, and a refined count can at worst show one frame early.
    func apply(_ delta: CloudDelta, now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        let time = Float(now - epoch)
        state.withLock { s in
            let end = delta.start + delta.added.count
            // A delta from before `reset()` no longer fits; the next one starts at 0 again.
            guard delta.start <= s.count, end <= capacity else { return }
            let points = buffers.points.contents().assumingMemoryBound(to: SIMD4<Float>.self)
            for (i, p) in delta.added.enumerated() {
                points[delta.start + i] = SIMD4(p, time)
            }
            let observations = buffers.observations.contents().assumingMemoryBound(to: UInt16.self)
            for (index, count) in zip(delta.touched, delta.observations) where Int(index) < end {
                observations[Int(index)] = count
            }
            s.count = max(s.count, end)
        }
    }

    /// A piece of surface ARKit added or refined, from the capture queue. Only kept while
    /// recording, so a piece still on its way when a capture is discarded doesn't come back.
    func setPatch(_ patch: SurfacePatch, now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        let vertexCount = patch.vertices.count
        guard patch.indices.allSatisfy({ Int($0) < vertexCount }) else { return }
        let edges = Self.edges(of: patch.indices)
        guard !edges.isEmpty else { return }
        let world = patch.vertices.map { v -> SIMD4<Float> in
            let p = patch.transform * SIMD4(v, 1)
            return SIMD4(p.x, p.y, p.z, 1)
        }
        let triangles = Array(patch.indices.prefix(patch.indices.count / 3 * 3))
        let device = library.device
        guard
            let vertexBuffer = device.makeBuffer(
                bytes: world, length: world.count * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared),
            let triangleBuffer = device.makeBuffer(
                bytes: triangles, length: triangles.count * MemoryLayout<UInt32>.stride, options: .storageModeShared),
            let edgeBuffer = device.makeBuffer(
                bytes: edges, length: edges.count * MemoryLayout<SIMD2<UInt32>>.stride, options: .storageModeShared)
        else { return }
        state.withLock { s in
            guard s.isRecording else { return }
            s.meshes[patch.id] = Mesh(
                vertices: vertexBuffer, triangles: triangleBuffer, indexCount: triangles.count, edges: edgeBuffer,
                edgeCount: edges.count, refined: now, opacity: s.meshes[patch.id]?.opacity ?? 0)
        }
    }

    func removePatches(_ ids: [UUID]) {
        state.withLock { s in
            for id in ids { s.meshes[id] = nil }
        }
    }

    func reset() {
        state.withLock {
            $0.count = 0
            $0.meshes = [:]
            $0.wave = nil
        }
    }

    /// The camera RealityKit renders this frame with.
    func setCamera(_ cameraToWorld: simd_float4x4) {
        state.withLock { $0.cameraToWorld = cameraToWorld }
    }

    /// Where the centre of the view meets the surface; waves start there.
    func setAim(_ aim: SIMD3<Float>?) {
        state.withLock { $0.aim = aim }
    }

    func setRecording(_ isRecording: Bool, now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        let time = now - epoch
        state.withLock { s in
            if s.isRecording, !isRecording, s.animatesWave, s.count > 0 {
                let camera = s.cameraToWorld.columns.3
                let origin = s.aim ?? SIMD3(camera.x, camera.y, camera.z)
                s.wave = Wave(origin: origin, start: time, shape: Self.finishWave)
            }
            s.isRecording = isRecording
        }
    }

    /// Off under Reduce Motion: the points and lines stay, no wave runs.
    func setAnimatesWave(_ animates: Bool) {
        state.withLock { $0.animatesWave = animates }
    }

    /// Each edge of a triangle mesh once, as (lower, higher) vertex index.
    static func edges(of indices: [UInt32]) -> [SIMD2<UInt32>] {
        var keys: [UInt64] = []
        keys.reserveCapacity(indices.count)
        func key(_ a: UInt32, _ b: UInt32) -> UInt64 { UInt64(min(a, b)) << 32 | UInt64(max(a, b)) }
        var t = 0
        while t + 2 < indices.count {
            let (a, b, c) = (indices[t], indices[t + 1], indices[t + 2])
            keys.append(key(a, b))
            keys.append(key(b, c))
            keys.append(key(c, a))
            t += 3
        }
        keys.sort()
        var edges: [SIMD2<UInt32>] = []
        edges.reserveCapacity(keys.count / 2)
        var last: UInt64?
        for k in keys where k != last {
            let (low, high) = (UInt32(truncatingIfNeeded: k >> 32), UInt32(truncatingIfNeeded: k))
            if low != high { edges.append(SIMD2(low, high)) }
            last = k
        }
        return edges
    }

    // MARK: Drawing

    /// Copies RealityKit's frame to the target, dimmed while recording, and draws the wireframe
    /// and the points on it.
    func draw(_ context: ARView.PostProcessContext, now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        let target = context.targetColorTexture
        let time = now - epoch
        let frame = state.withLock { s -> Frame? in
            guard let pipelines = pipelines(for: target.pixelFormat, in: &s),
                let depth = depthTarget(width: target.width, height: target.height, in: &s)
            else { return nil }
            let uniforms = advance(
                &s, to: time, now: now, projection: context.projection, width: target.width, height: target.height)
            return Frame(
                pipelines: pipelines, depth: depth, uniforms: uniforms, count: s.count, meshes: Array(s.meshes.values),
                reversedDepth: Self.hasReversedDepth(context.projection))
        }
        guard let frame,
            let encoder = context.commandBuffer.makeRenderCommandEncoder(
                descriptor: Self.pass(target, depth: frame.depth.texture, reversed: frame.reversedDepth))
        else {
            Self.copy(context)
            return
        }
        let p = frame.pipelines
        let convention = frame.reversedDepth ? 1 : 0
        var uniforms = frame.uniforms
        let uniformSize = MemoryLayout<Uniforms>.stride

        encoder.setRenderPipelineState(p.feed)
        encoder.setDepthStencilState(p.noDepth)
        encoder.setFragmentTexture(context.sourceColorTexture, index: 0)
        encoder.setFragmentBytes(&uniforms, length: uniformSize, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)

        if !frame.meshes.isEmpty {
            // Every surface into depth first, so a line is hidden by any nearer surface.
            encoder.setRenderPipelineState(p.meshDepth)
            encoder.setDepthStencilState(p.writeDepth[convention])
            encoder.setVertexBytes(&uniforms, length: uniformSize, index: 2)
            for mesh in frame.meshes {
                encoder.setVertexBuffer(mesh.vertices, offset: 0, index: 0)
                encoder.drawIndexedPrimitives(
                    type: .triangle, indexCount: mesh.indexCount, indexType: .uint32, indexBuffer: mesh.triangles,
                    indexBufferOffset: 0)
            }
            encoder.setRenderPipelineState(p.lines)
            encoder.setDepthStencilState(p.testDepth[convention])
            for mesh in frame.meshes where mesh.opacity > 0.002 {
                var style = SIMD4<Float>(mesh.opacity, 0, 0, 0)
                encoder.setVertexBuffer(mesh.vertices, offset: 0, index: 0)
                encoder.setVertexBuffer(mesh.edges, offset: 0, index: 1)
                encoder.setVertexBytes(&style, length: MemoryLayout<SIMD4<Float>>.stride, index: 3)
                encoder.drawPrimitives(
                    type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: mesh.edgeCount)
            }
        }

        if frame.count > 0 {
            encoder.setRenderPipelineState(p.points)
            encoder.setDepthStencilState(p.testDepth[convention])
            encoder.setVertexBuffer(buffers.points, offset: 0, index: 0)
            encoder.setVertexBuffer(buffers.observations, offset: 0, index: 1)
            encoder.setVertexBytes(&uniforms, length: uniformSize, index: 2)
            encoder.drawPrimitives(type: .point, vertexStart: 0, vertexCount: frame.count)
        }
        encoder.endEncoding()
    }

    /// Moves the dimming, the wireframe glow and the wave on to `time` and returns this
    /// frame's uniforms. `now` is the clock patches are timed with.
    private func advance(
        _ s: inout State, to time: TimeInterval, now: TimeInterval, projection: simd_float4x4, width: Int, height: Int
    ) -> Uniforms {
        let dt = s.lastDraw.map { min(max(time - $0, 0), 0.1) } ?? 0
        s.lastDraw = time
        let dimTarget: Float = s.isRecording ? 1 : 0
        s.dim = dimTarget + (s.dim - dimTarget) * Float(exp(-dt / Self.dimTime))

        for (id, mesh) in s.meshes {
            let target = CoverageGlow.target(sinceRefined: now - mesh.refined)
            s.meshes[id]?.opacity = CoverageGlow.step(mesh.opacity, toward: target, dt: dt)
        }

        if s.isRecording, s.animatesWave {
            if let aim = s.aim, s.wave.map({ time - $0.start >= Self.wavePeriod }) ?? true {
                s.wave = Wave(origin: aim, start: time, shape: Self.scanWave)
            }
        } else if let wave = s.wave, s.animatesWave, wave.shape == Self.finishWave,
            (time - wave.start) * Double(wave.shape.speed) < Double(wave.shape.reach)
        {
            // The finishing sweep runs its course.
        } else {
            s.wave = nil
        }

        let camera = s.cameraToWorld.columns.3
        return Uniforms(
            viewProjection: projection * s.cameraToWorld.inverse,
            camera: SIMD4(camera.x, camera.y, camera.z, Float(time)),
            wave: s.wave.map { SIMD4($0.origin, Float(time - $0.start)) } ?? SIMD4(0, 0, 0, -1),
            waveShape: (s.wave?.shape ?? Self.scanWave).vector,
            style: SIMD4(
                projection.columns.1.y * Float(height) / 2, s.dim, Self.lineHalfWidth(height: height), 0),
            screen: SIMD4(Float(width), Float(height), Float(height) / 2556, 0),
            aim: s.aim.map { SIMD4($0, 1) } ?? .zero)
    }

    private func pipelines(for format: MTLPixelFormat, in s: inout State) -> Pipelines? {
        if let cached = s.pipelines[format.rawValue] { return cached }
        func descriptor(_ vertex: String, _ fragment: String?) -> MTLRenderPipelineDescriptor {
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = library.makeFunction(name: vertex)
            d.fragmentFunction = fragment.flatMap { library.makeFunction(name: $0) }
            d.colorAttachments[0].pixelFormat = format
            d.depthAttachmentPixelFormat = .depth32Float
            return d
        }
        func premultiplied(_ d: MTLRenderPipelineDescriptor) -> MTLRenderPipelineDescriptor {
            let blend = d.colorAttachments[0]!
            blend.isBlendingEnabled = true
            blend.sourceRGBBlendFactor = .one  // the shaders premultiply
            blend.sourceAlphaBlendFactor = .one
            blend.destinationRGBBlendFactor = .oneMinusSourceAlpha
            blend.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            return d
        }
        let meshDepth = descriptor("meshDepthVertex", nil)
        meshDepth.colorAttachments[0].writeMask = []

        func depthState(_ compare: MTLCompareFunction, writes: Bool) -> (any MTLDepthStencilState)? {
            let d = MTLDepthStencilDescriptor()
            d.depthCompareFunction = compare
            d.isDepthWriteEnabled = writes
            return library.device.makeDepthStencilState(descriptor: d)
        }
        let device = library.device
        guard let feed = try? device.makeRenderPipelineState(descriptor: descriptor("feedVertex", "feedFragment")),
            let points = try? device.makeRenderPipelineState(
                descriptor: premultiplied(descriptor("cloudVertex", "cloudFragment"))),
            let meshDepthState = try? device.makeRenderPipelineState(descriptor: meshDepth),
            let lines = try? device.makeRenderPipelineState(
                descriptor: premultiplied(descriptor("lineVertex", "lineFragment"))),
            let noDepth = depthState(.always, writes: false),
            let write = depthState(.less, writes: true), let writeReversed = depthState(.greater, writes: true),
            let test = depthState(.lessEqual, writes: false),
            let testReversed = depthState(.greaterEqual, writes: false)
        else { return nil }
        let pipelines = Pipelines(
            feed: feed, points: points, meshDepth: meshDepthState, lines: lines, noDepth: noDepth,
            writeDepth: [write, writeReversed], testDepth: [test, testReversed])
        s.pipelines[format.rawValue] = pipelines
        return pipelines
    }

    private func depthTarget(width: Int, height: Int, in s: inout State) -> DepthTarget? {
        if let depth = s.depth, depth.texture.width == width, depth.texture.height == height { return depth }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: width, height: height, mipmapped: false)
        descriptor.usage = .renderTarget
        #if targetEnvironment(simulator)
            descriptor.storageMode = .private
        #else
            descriptor.storageMode = .memoryless
        #endif
        guard let texture = library.device.makeTexture(descriptor: descriptor) else { return nil }
        s.depth = DepthTarget(texture: texture)
        return s.depth
    }

    /// Whether `projection` puts the near plane at depth 1 and the far one at 0, as engines often
    /// do for precision. Read from the matrix rather than assumed.
    static func hasReversedDepth(_ projection: simd_float4x4) -> Bool {
        func depth(at distance: Float) -> Float {
            let clip = projection * SIMD4(0, 0, -distance, 1)
            return clip.z / clip.w
        }
        return depth(at: 10) < depth(at: 1)
    }

    private static func pass(_ target: any MTLTexture, depth: any MTLTexture, reversed: Bool) -> MTLRenderPassDescriptor {
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .dontCare  // the feed covers every pixel
        pass.colorAttachments[0].storeAction = .store
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.clearDepth = reversed ? 0 : 1
        pass.depthAttachment.storeAction = .dontCare
        return pass
    }

    /// If drawing is impossible, the frame must still reach the screen unchanged.
    private static func copy(_ context: ARView.PostProcessContext) {
        guard context.sourceColorTexture.pixelFormat == context.targetColorTexture.pixelFormat,
            let blit = context.commandBuffer.makeBlitCommandEncoder()
        else { return }
        blit.copy(from: context.sourceColorTexture, to: context.targetColorTexture)
        blit.endEncoding()
    }
}
