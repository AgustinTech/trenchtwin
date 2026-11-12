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

/// Draws the cloud being captured over the camera image. It runs as RealityKit's post-process
/// step, inside the frame RealityKit renders, so the points stay pinned to the video.
///
/// It shows exactly what will be uploaded, the voxel cloud, coloured by how often each point
/// has been measured: cyan when seen once, white once solid. Sweeping a surface again turns it
/// white, which is what a good capture needs. While recording, a scan wave runs out from where
/// the camera points, and the camera image steps back so the points read on top.
nonisolated final class CloudRenderer: Sendable {
    /// Matches `PointCloud.metal`.
    struct Uniforms {
        var viewProjection: simd_float4x4
        /// xyz: camera position; w: now, in seconds.
        var camera: SIMD4<Float>
        /// xyz: where the current wave started; w: its age in seconds, negative when none.
        var wave: SIMD4<Float>
        /// x: focal length in pixels; y: how far the camera image is dimmed, 0...1.
        var style: SIMD4<Float>
    }

    /// A new wave leaves this often while recording.
    static let wavePeriod: TimeInterval = 2.6
    /// Time constant for the camera image stepping back when recording starts, and returning.
    static let dimTime: TimeInterval = 0.3

    private struct Pipelines {
        let feed: any MTLRenderPipelineState
        let points: any MTLRenderPipelineState
    }

    /// `MTLBuffer` isn't marked `Sendable`. These references never change; the CPU writes the
    /// contents only under `state`'s lock, and the GPU only reads them.
    private struct Buffers: @unchecked Sendable {
        let points: any MTLBuffer
        let observations: any MTLBuffer
    }

    private struct State {
        var count = 0
        var cameraToWorld = matrix_identity_float4x4
        var aim: SIMD3<Float>?
        var wave: (origin: SIMD3<Float>, start: TimeInterval)?
        var isRecording = false
        var animatesWave = true
        var dim: Float = 0
        var lastDraw: TimeInterval?
        var pipelines: [UInt: Pipelines] = [:]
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

    func reset() {
        state.withLock {
            $0.count = 0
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

    func setRecording(_ isRecording: Bool) {
        state.withLock { $0.isRecording = isRecording }
    }

    /// Off under Reduce Motion: the points stay, the wave doesn't run.
    func setAnimatesWave(_ animates: Bool) {
        state.withLock { $0.animatesWave = animates }
    }

    // MARK: Drawing

    /// Copies RealityKit's frame to the target, dimmed while recording, and draws the points on it.
    func draw(_ context: ARView.PostProcessContext, now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        let target = context.targetColorTexture
        let time = now - epoch
        state.withLock { s in
            guard let pipelines = pipelines(for: target.pixelFormat, in: &s),
                let encoder = context.commandBuffer.makeRenderCommandEncoder(descriptor: Self.pass(target))
            else {
                Self.copy(context)
                return
            }
            var uniforms = advance(&s, to: time, projection: context.projection, height: target.height)
            encoder.setRenderPipelineState(pipelines.feed)
            encoder.setFragmentTexture(context.sourceColorTexture, index: 0)
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 0)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            if s.count > 0 {
                encoder.setRenderPipelineState(pipelines.points)
                encoder.setVertexBuffer(buffers.points, offset: 0, index: 0)
                encoder.setVertexBuffer(buffers.observations, offset: 0, index: 1)
                encoder.setVertexBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 2)
                encoder.drawPrimitives(type: .point, vertexStart: 0, vertexCount: s.count)
            }
            encoder.endEncoding()
        }
    }

    /// Moves the dimming and the wave on to `time` and returns this frame's uniforms.
    private func advance(_ s: inout State, to time: TimeInterval, projection: simd_float4x4, height: Int) -> Uniforms {
        let dt = s.lastDraw.map { min(max(time - $0, 0), 0.1) } ?? 0
        s.lastDraw = time
        let dimTarget: Float = s.isRecording ? 1 : 0
        s.dim = dimTarget + (s.dim - dimTarget) * Float(exp(-dt / Self.dimTime))

        if !s.isRecording || !s.animatesWave {
            s.wave = nil
        } else if let aim = s.aim, s.wave.map({ time - $0.start >= Self.wavePeriod }) ?? true {
            s.wave = (aim, time)
        }

        let camera = s.cameraToWorld.columns.3
        return Uniforms(
            viewProjection: projection * s.cameraToWorld.inverse,
            camera: SIMD4(camera.x, camera.y, camera.z, Float(time)),
            wave: s.wave.map { SIMD4($0.origin, Float(time - $0.start)) } ?? SIMD4(0, 0, 0, -1),
            style: SIMD4(projection.columns.1.y * Float(height) / 2, s.dim, 0, 0))
    }

    private func pipelines(for format: MTLPixelFormat, in s: inout State) -> Pipelines? {
        if let cached = s.pipelines[format.rawValue] { return cached }
        let feed = MTLRenderPipelineDescriptor()
        feed.vertexFunction = library.makeFunction(name: "feedVertex")
        feed.fragmentFunction = library.makeFunction(name: "feedFragment")
        feed.colorAttachments[0].pixelFormat = format

        let points = MTLRenderPipelineDescriptor()
        points.vertexFunction = library.makeFunction(name: "cloudVertex")
        points.fragmentFunction = library.makeFunction(name: "cloudFragment")
        let blend = points.colorAttachments[0]!
        blend.pixelFormat = format
        blend.isBlendingEnabled = true
        blend.sourceRGBBlendFactor = .one  // the shader premultiplies
        blend.sourceAlphaBlendFactor = .one
        blend.destinationRGBBlendFactor = .oneMinusSourceAlpha
        blend.destinationAlphaBlendFactor = .oneMinusSourceAlpha

        guard let feedState = try? library.device.makeRenderPipelineState(descriptor: feed),
            let pointsState = try? library.device.makeRenderPipelineState(descriptor: points)
        else { return nil }
        let pipelines = Pipelines(feed: feedState, points: pointsState)
        s.pipelines[format.rawValue] = pipelines
        return pipelines
    }

    private static func pass(_ target: any MTLTexture) -> MTLRenderPassDescriptor {
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .dontCare  // the feed covers every pixel
        pass.colorAttachments[0].storeAction = .store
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
