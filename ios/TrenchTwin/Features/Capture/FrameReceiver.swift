import ARKit
import Synchronization
import TrenchTwinKit

/// What the capture screen shows, sent from the frame queue about ten times a second.
nonisolated struct CaptureStatus: Sendable, Equatable {
    var hint: CaptureHint = .startTracking
    var pointCount = 0
    var isFull = false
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
    struct State {
        var cloud = VoxelAccumulator()
        var motion = MotionMeter()
        var debouncer = HintDebouncer()
        var isRecording = false
        var medianDepth: Float?
        var lastDepthTime: TimeInterval = 0
        var lastStatusTime: TimeInterval = 0
        var lastPatchTimes: [UUID: TimeInterval] = [:]
    }

    /// Depth frames read per second: enough to fill gaps at walking pace without
    /// re-measuring the same surface sixty times a second.
    static let depthInterval: TimeInterval = 1.0 / 10
    static let statusInterval: TimeInterval = 1.0 / 10
    /// Rebuilding a surface patch costs more than a depth frame; twice a second is plenty.
    static let patchInterval: TimeInterval = 0.5

    let queue = DispatchQueue(label: "io.trenchtwin.capture", qos: .userInitiated)
    private let state = Mutex(State())
    private let onStatus: @Sendable (CaptureStatus) -> Void
    private let onPatch: @Sendable (SurfacePatch) -> Void
    private let onRemovePatches: @Sendable ([UUID]) -> Void
    private let onFailure: @Sendable (any Error) -> Void

    init(
        onStatus: @escaping @Sendable (CaptureStatus) -> Void,
        onPatch: @escaping @Sendable (SurfacePatch) -> Void,
        onRemovePatches: @escaping @Sendable ([UUID]) -> Void,
        onFailure: @escaping @Sendable (any Error) -> Void
    ) {
        self.onStatus = onStatus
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
        }
    }

    /// The cloud as PLY in TrenchTwin's frame (z up).
    func exportPLY() throws -> Data {
        try state.withLock { try $0.cloud.ply() }
    }

    // MARK: ARSessionDelegate

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let time = frame.timestamp
        let camera = frame.camera
        let tracking = TrackingQuality(camera.trackingState)
        let position = SIMD3(camera.transform.columns.3.x, camera.transform.columns.3.y, camera.transform.columns.3.z)
        let (isRecording, isDue) = state.withLock { s in
            s.motion.update(position: position, time: time)
            let isDue = time - s.lastDepthTime >= Self.depthInterval
            if isDue { s.lastDepthTime = time }
            return (s.isRecording, isDue)
        }

        var median: Float?
        var points: [ColoredPoint] = []
        if isDue, tracking == .normal, let data = frame.sceneDepth, let depth = DepthFrame(data, camera: camera) {
            median = depth.medianDepth()
            if isRecording {
                points = CameraImage.colour(depth.samples(), from: frame.capturedImage)
            }
        }

        let status: CaptureStatus? = state.withLock { s in
            if isDue { s.medianDepth = median }
            if !points.isEmpty { s.cloud.insert(points) }
            guard time - s.lastStatusTime >= Self.statusInterval else { return nil }
            s.lastStatusTime = time
            let hint = CaptureGuidance.hint(
                tracking: tracking, speed: s.motion.speed, medianDepth: s.medianDepth,
                isRecording: s.isRecording, isFull: s.cloud.isFull)
            return CaptureStatus(
                hint: s.debouncer.update(hint, at: time), pointCount: s.cloud.count, isFull: s.cloud.isFull)
        }
        if let status { onStatus(status) }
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
