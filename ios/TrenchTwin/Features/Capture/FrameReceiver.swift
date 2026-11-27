import ARKit
import Synchronization
import TrenchTwinKit

/// What the capture screen shows, sent from the frame queue about ten times a second.
nonisolated struct CaptureStatus: Sendable, Equatable {
    var hint: CaptureHint = .startTracking
    var pointCount = 0
    var isFull = false
    /// Share of the cloud's capacity in use, 0...1.
    var fill: Double = 0
    /// Metres from the camera to what the centre of the view points at.
    var distance: Float?
    /// Where the centre of the view meets the surface, in ARKit's world.
    var aim: SIMD3<Float>?
    /// Length covered along the trench so far, in metres.
    var length: Float = 0
    /// Time spent recording this capture.
    var recordedSeconds = 0
    var trench = TrenchStatus()
}

/// What the capture screen shows about the trench.
nonisolated struct TrenchStatus: Sendable, Equatable {
    var state: TrenchFocus.State = .searching
    var width: Float?
    var depth: Float?
    /// The opening at ground height, in ARKit's world.
    var outline: [SIMD3<Float>] = []

    init() {}

    init(_ focus: TrenchFocus) {
        state = focus.state
        width = focus.detection?.width
        depth = focus.detection?.depth
        outline = focus.detection?.outline ?? []
    }
}

/// A piece of ARKit's reconstructed surface, copied out of its anchor for the coverage overlay.
nonisolated struct SurfacePatch: Sendable {
    var id: UUID
    var transform: simd_float4x4
    var vertices: [SIMD3<Float>]
    var indices: [UInt32]
}

/// Receives ARKit callbacks on its own queue. While recording, it turns LiDAR depth into
/// coloured points and merges them into the voxel cloud. It copies what it needs and returns
/// at once, so ARKit never runs out of frames and the main thread stays free for the UI.
nonisolated final class FrameReceiver: NSObject, ARSessionDelegate, Sendable {
    /// Points a capture can hold; the live view draws the same number.
    static let capacity = 1_000_000

    struct State {
        var cloud = VoxelAccumulator(capacity: FrameReceiver.capacity)
        var motion = MotionMeter()
        var debouncer = HintDebouncer()
        var isRecording = false
        var medianDepth: Float?
        var centreDepth: Float?
        var aim: SIMD3<Float>?
        var length: Float = 0
        var lengthCount = 0
        var recorded: TimeInterval = 0
        var lastFrameTime: TimeInterval?
        var lastDepthTime: TimeInterval = 0
        var lastStatusTime: TimeInterval = 0
        var lastPatchTimes: [UUID: TimeInterval] = [:]
        /// Everything in view, coarsely and whether recording or not: the trench is searched
        /// here, so it can be found before recording and past the region kept so far.
        var seen = VoxelAccumulator(voxelSize: 0.05, capacity: 200_000)
        var focus = TrenchFocus()
        var cameraHeight: Float?
        var isDetecting = false
        /// While the capture is under review, what it keeps stays as the person saw it.
        var isFocusFrozen = false
        var focusRun = 0
        var lastDetectionTime: TimeInterval = 0
    }

    /// Depth frames read per second: enough to fill gaps at walking pace without
    /// re-measuring the same surface sixty times a second.
    static let depthInterval: TimeInterval = 1.0 / 10
    static let statusInterval: TimeInterval = 1.0 / 10
    /// Rebuilding a surface patch costs more than a depth frame; twice a second is plenty.
    static let patchInterval: TimeInterval = 0.5
    static let detectionInterval: TimeInterval = 0.5
    /// Time constant of the phone's height, so lowering it into the trench for a moment doesn't
    /// move what counts as the ground.
    static let heightSmoothing: TimeInterval = 3

    let queue = DispatchQueue(label: "io.trenchtwin.capture", qos: .userInitiated)
    private let detectionQueue = DispatchQueue(label: "io.trenchtwin.detection", qos: .utility)
    private let state = Mutex(State())
    private let onStatus: @Sendable (CaptureStatus) -> Void
    private let onCloud: @Sendable (CloudDelta) -> Void
    private let onPatch: @Sendable (SurfacePatch) -> Void
    private let onRemovePatches: @Sendable ([UUID]) -> Void
    private let onFailure: @Sendable (any Error) -> Void

    init(
        onStatus: @escaping @Sendable (CaptureStatus) -> Void,
        onCloud: @escaping @Sendable (CloudDelta) -> Void,
        onPatch: @escaping @Sendable (SurfacePatch) -> Void,
        onRemovePatches: @escaping @Sendable ([UUID]) -> Void,
        onFailure: @escaping @Sendable (any Error) -> Void
    ) {
        self.onStatus = onStatus
        self.onCloud = onCloud
        self.onPatch = onPatch
        self.onRemovePatches = onRemovePatches
        self.onFailure = onFailure
    }

    func setRecording(_ isRecording: Bool) {
        state.withLock { $0.isRecording = isRecording }
    }

    /// Empties the cloud for a new capture.
    func reset() {
        state.withLock {
            $0.cloud.removeAll()
            $0.lastPatchTimes = [:]
            $0.length = 0
            $0.lengthCount = 0
            $0.recorded = 0
        }
    }

    /// The cloud as PLY in TrenchTwin's frame (z up); `focused` keeps to the trench, if one is held.
    func exportPLY(focused: Bool = true) throws -> Data {
        try state.withLock { try $0.cloud.ply(keeping: focused ? $0.focus.captureRegion : nil) }
    }

    /// Points the focused export would keep, or `nil` when no trench is held.
    func focusedPointCount() -> Int? {
        let (cloud, region) = state.withLock { ($0.cloud, $0.focus.captureRegion) }
        return region.map(cloud.count(in:))
    }

    func acceptTrench() {
        state.withLock { $0.focus.acceptCandidate() }
    }

    func recordEverything() {
        state.withLock { $0.focus.recordEverything() }
    }

    func resumeDetection() {
        state.withLock { $0.focus.resume() }
    }

    func setFocusFrozen(_ isFrozen: Bool) {
        state.withLock { $0.isFocusFrozen = isFrozen }
    }

    /// Forgets the trench and what was seen, for a new capture or a new world origin.
    func resetFocus() {
        state.withLock {
            $0.seen.removeAll()
            $0.focus = TrenchFocus()
            $0.cameraHeight = nil
            $0.isFocusFrozen = false
            $0.focusRun += 1
        }
    }

    // MARK: ARSessionDelegate

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let time = frame.timestamp
        let camera = frame.camera
        let tracking = TrackingQuality(camera.trackingState)
        let pose = camera.transform
        let position = SIMD3(pose.columns.3.x, pose.columns.3.y, pose.columns.3.z)
        let forward = -SIMD3(pose.columns.2.x, pose.columns.2.y, pose.columns.2.z)
        let (isRecording, isDue, region, isWatching) = state.withLock { s in
            s.motion.update(position: position, time: time)
            // A long gap (an interruption) doesn't count as recording time.
            if s.isRecording, let last = s.lastFrameTime { s.recorded += min(max(time - last, 0), 0.25) }
            if let height = s.cameraHeight, let last = s.lastFrameTime {
                let blend = 1 - exp(-max(time - last, 0) / Self.heightSmoothing)
                s.cameraHeight = height + (position.y - height) * Float(blend)
            } else {
                s.cameraHeight = position.y
            }
            s.lastFrameTime = time
            let isDue = time - s.lastDepthTime >= Self.depthInterval
            if isDue { s.lastDepthTime = time }
            return (s.isRecording, isDue, s.focus.captureRegion, !s.isFocusFrozen && s.focus.state != .off)
        }

        var median: Float?
        var centre: Float?
        var points: [ColoredPoint] = []
        var seen: [ColoredPoint] = []
        if isDue, tracking == .normal, let data = frame.sceneDepth, let depth = DepthFrame(data, camera: camera) {
            median = depth.medianDepth()
            centre = depth.centreDepth()
            if isWatching {
                // Medium confidence too: dark soil at the far side of a trench rarely reads high.
                seen = depth.samples(step: 4, minConfidence: 1).map {
                    ColoredPoint(position: $0.position, color: .zero)
                }
            }
            if isRecording {
                let samples = depth.samples()
                let kept = region.map { region in samples.filter { region.contains($0.position) } } ?? samples
                points = CameraImage.colour(kept, from: frame.capturedImage)
            }
        }

        let (delta, status) = state.withLock { s -> (CloudDelta?, CaptureStatus?) in
            if isDue {
                s.medianDepth = median
                s.centreDepth = centre
                // At the centre of the view the depth runs along the viewing axis.
                s.aim = centre.map { position + forward * $0 }
            }
            if !seen.isEmpty {
                s.seen.insert(seen)
                // Past this the trench can't be followed, so stop limiting what is recorded.
                if s.seen.isFull { s.focus.recordEverything() }
            }
            var delta: CloudDelta?
            if !points.isEmpty {
                let start = s.cloud.count
                var touched: [Int32] = []
                s.cloud.insert(points, touched: &touched)
                delta = CloudDelta(
                    start: start, added: Array(s.cloud.positions[start...]), touched: touched,
                    observations: touched.map { s.cloud.observations[Int($0)] })
            }
            guard time - s.lastStatusTime >= Self.statusInterval else { return (delta, nil) }
            s.lastStatusTime = time
            if s.cloud.count != s.lengthCount {
                // At most ~20 000 points, so this stays cheap as the cloud grows.
                s.length = ScanExtent.length(of: s.cloud.positions, step: max(s.cloud.count / 20_000, 1))
                s.lengthCount = s.cloud.count
            }
            let hint = CaptureGuidance.hint(
                tracking: tracking, speed: s.motion.speed, medianDepth: s.medianDepth,
                isRecording: s.isRecording, isFull: s.cloud.isFull)
            let status = CaptureStatus(
                hint: s.debouncer.update(hint, at: time), pointCount: s.cloud.count, isFull: s.cloud.isFull,
                fill: Double(s.cloud.count) / Double(s.cloud.capacity), distance: s.centreDepth, aim: s.aim,
                length: s.length, recordedSeconds: Int(s.recorded), trench: TrenchStatus(s.focus))
            return (delta, status)
        }
        if let delta { onCloud(delta) }
        if let status { onStatus(status) }
        if isDue, tracking == .normal { detectTrench(at: time) }
    }

    /// Searches what has been seen on its own queue, one search at a time.
    private func detectTrench(at time: TimeInterval) {
        let job = state.withLock { s -> (points: [SIMD3<Float>], height: Float, run: Int)? in
            guard !s.isDetecting, !s.isFocusFrozen, s.focus.state != .off,
                time - s.lastDetectionTime >= Self.detectionInterval, let height = s.cameraHeight
            else { return nil }
            s.isDetecting = true
            s.lastDetectionTime = time
            return (s.seen.positions, height, s.focusRun)
        }
        guard let job else { return }
        detectionQueue.async { [self] in
            let found = TrenchDetector.detect(points: job.points, cameraHeight: job.height)
            state.withLock { s in
                s.isDetecting = false
                if s.focusRun == job.run, !s.isFocusFrozen { s.focus.update(found) }
            }
        }
    }

    func session(_ session: ARSession, didAdd anchors: [ARAnchor]) {
        sendPatches(anchors)
    }

    func session(_ session: ARSession, didUpdate anchors: [ARAnchor]) {
        sendPatches(anchors)
    }

    func session(_ session: ARSession, didRemove anchors: [ARAnchor]) {
        let ids = anchors.compactMap { ($0 as? ARMeshAnchor)?.identifier }
        if !ids.isEmpty { onRemovePatches(ids) }
    }

    func session(_ session: ARSession, didFailWithError error: any Error) {
        onFailure(error)
    }

    /// The overlay shows what ARKit has seen since recording started, at most twice a second
    /// per patch.
    private func sendPatches(_ anchors: [ARAnchor]) {
        let now = ProcessInfo.processInfo.systemUptime
        for case let anchor as ARMeshAnchor in anchors {
            let isDue = state.withLock { s in
                guard s.isRecording else { return false }
                if let last = s.lastPatchTimes[anchor.identifier], now - last < Self.patchInterval { return false }
                s.lastPatchTimes[anchor.identifier] = now
                return true
            }
            if isDue { onPatch(SurfacePatch(anchor)) }
        }
    }
}

// MARK: - Copying out of ARKit's buffers

nonisolated extension TrackingQuality {
    init(_ state: ARCamera.TrackingState) {
        switch state {
        case .notAvailable: self = .unavailable
        case .normal: self = .normal
        case .limited(.initializing): self = .initializing
        case .limited(.relocalizing): self = .relocalizing
        case .limited(.excessiveMotion): self = .excessiveMotion
        case .limited(.insufficientFeatures): self = .insufficientFeatures
        case .limited: self = .initializing
        }
    }
}

nonisolated extension DepthFrame {
    /// Copies a LiDAR depth map and its confidence, with intrinsics scaled to the map.
    init?(_ data: ARDepthData, camera: ARCamera) {
        let map = data.depthMap
        guard CVPixelBufferGetPixelFormatType(map) == kCVPixelFormatType_DepthFloat32 else { return nil }
        let width = CVPixelBufferGetWidth(map)
        let height = CVPixelBufferGetHeight(map)
        guard let depth: [Float] = Self.copy(map, width: width, height: height) else { return nil }
        var confidence: [UInt8]?
        if let confidenceMap = data.confidenceMap,
            CVPixelBufferGetPixelFormatType(confidenceMap) == kCVPixelFormatType_OneComponent8
        {
            confidence = Self.copy(confidenceMap, width: width, height: height)
        }
        let image = SIMD2(Float(camera.imageResolution.width), Float(camera.imageResolution.height))
        self.init(
            width: width, height: height, depth: depth, confidence: confidence,
            intrinsics: Self.scale(intrinsics: camera.intrinsics, from: image, to: SIMD2(Float(width), Float(height))),
            cameraToWorld: camera.transform)
    }

    /// Row by row, since a pixel buffer's rows may be padded.
    private static func copy<T>(_ buffer: CVPixelBuffer, width: Int, height: Int) -> [T]? {
        guard CVPixelBufferGetWidth(buffer) == width, CVPixelBufferGetHeight(buffer) == height else { return nil }
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        return [T](unsafeUninitializedCapacity: width * height) { out, count in
            let destination = UnsafeMutableRawPointer(out.baseAddress!)
            for row in 0..<height {
                (destination + row * width * MemoryLayout<T>.stride)
                    .copyMemory(from: base + row * rowBytes, byteCount: width * MemoryLayout<T>.stride)
            }
            count = width * height
        }
    }
}

/// Reads point colours from ARKit's camera image (bi-planar YCbCr: full-size luma plane,
/// half-size interleaved chroma plane). The depth map covers the same view, so a sample's
/// `uv` locates its pixel directly.
nonisolated enum CameraImage {
    static func colour(_ samples: [DepthFrame.Sample], from image: CVPixelBuffer) -> [ColoredPoint] {
        let grey = SIMD3<UInt8>(repeating: 128)
        guard CVPixelBufferGetPlaneCount(image) >= 2 else {
            return samples.map { ColoredPoint(position: $0.position, color: grey) }
        }
        CVPixelBufferLockBaseAddress(image, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
        guard let lumaBase = CVPixelBufferGetBaseAddressOfPlane(image, 0),
            let chromaBase = CVPixelBufferGetBaseAddressOfPlane(image, 1)
        else { return samples.map { ColoredPoint(position: $0.position, color: grey) } }
        let luma = lumaBase.assumingMemoryBound(to: UInt8.self)
        let chroma = chromaBase.assumingMemoryBound(to: UInt8.self)
        let width = CVPixelBufferGetWidthOfPlane(image, 0)
        let height = CVPixelBufferGetHeightOfPlane(image, 0)
        let lumaRow = CVPixelBufferGetBytesPerRowOfPlane(image, 0)
        let chromaRow = CVPixelBufferGetBytesPerRowOfPlane(image, 1)
        return samples.map { sample in
            let x = min(Int(sample.uv.x * Float(width)), width - 1)
            let y = min(Int(sample.uv.y * Float(height)), height - 1)
            let c = (y / 2) * chromaRow + (x / 2) * 2
            let color = CameraColour.rgb(y: luma[y * lumaRow + x], cb: chroma[c], cr: chroma[c + 1])
            return ColoredPoint(position: sample.position, color: color)
        }
    }
}

nonisolated extension SurfacePatch {
    init(_ anchor: ARMeshAnchor) {
        let geometry = anchor.geometry
        let source = geometry.vertices
        let base = source.buffer.contents() + source.offset
        var vertices: [SIMD3<Float>] = []
        vertices.reserveCapacity(source.count)
        for i in 0..<source.count {
            // Packed float3: 12 bytes, so not readable as SIMD3<Float> (16).
            let p = (base + i * source.stride).assumingMemoryBound(to: Float.self)
            vertices.append(SIMD3(p[0], p[1], p[2]))
        }
        let faces = geometry.faces
        let count = faces.count * faces.indexCountPerPrimitive
        let indexBase = faces.buffer.contents()
        let indices: [UInt32] =
            faces.bytesPerIndex == 4
            ? Array(UnsafeBufferPointer(start: indexBase.assumingMemoryBound(to: UInt32.self), count: count))
            : UnsafeBufferPointer(start: indexBase.assumingMemoryBound(to: UInt16.self), count: count).map(UInt32.init)
        self.init(id: anchor.identifier, transform: anchor.transform, vertices: vertices, indices: indices)
    }
}
