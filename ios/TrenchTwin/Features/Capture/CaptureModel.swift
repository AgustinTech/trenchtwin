import ARKit
import Combine
import RealityKit
import SwiftUI
import TrenchTwinKit

/// Drives one LiDAR capture: the AR session, recording, the coverage overlay and the export.
@Observable
final class CaptureModel {
    enum Failure: Equatable {
        case cameraDenied
        case session(String)
        case export(String)
    }

    enum Phase: Equatable {
        case ready, recording, reviewing, exporting
        case failed(Failure)
    }

    private(set) var phase: Phase = .ready
    private(set) var status = CaptureStatus()

    /// Capture needs a LiDAR Scanner (iPhone Pro and iPad Pro); the Simulator has none.
    static var isSupported: Bool {
        ARWorldTrackingConfiguration.isSupported && ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
    }

    /// How bright each piece of the coverage wireframe is. Pieces ARKit is refining right now
    /// (where the camera points) light up quickly and stay lit; once the camera moves on they
    /// settle slowly to a calm level. The bright lines follow the phone, and what is already
    /// covered stays visible behind them. New pieces fade in the same way instead of popping on.
    nonisolated enum CoverageGlow {
        /// A refinement keeps a piece lit for this long. ARKit refines a piece in view at most
        /// every `FrameReceiver.patchInterval`, so it stays lit between refinements.
        static let hold: TimeInterval = FrameReceiver.patchInterval * 1.6
        /// Time constants for lighting up and for settling, in seconds.
        static let rise: TimeInterval = 0.12
        static let fall: TimeInterval = 0.6
        /// Opacity of covered surfaces the camera has moved away from.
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

    private struct OverlayPatch {
        let entity: ModelEntity
        var refined: TimeInterval
        var opacity: Float = 0
    }

    @ObservationIgnored private weak var view: ARView?
    @ObservationIgnored private let overlay = AnchorEntity(world: .zero)
    @ObservationIgnored private var patches: [UUID: OverlayPatch] = [:]
    @ObservationIgnored private var frameUpdates: (any Cancellable)?
    /// Bumped when the overlay is cleared, so meshes still being built for it are dropped.
    @ObservationIgnored private var overlayGeneration = 0
    @ObservationIgnored private var receiver: FrameReceiver!

    init() {
        receiver = FrameReceiver(
            onStatus: { [weak self] status in
                guard let self else { return }
                Task { @MainActor in self.apply(status) }
            },
            onPatch: { [weak self] patch in
                guard let self else { return }
                Task { @MainActor in await self.show(patch) }
            },
            onRemovePatches: { [weak self] ids in
                guard let self else { return }
                Task { @MainActor in self.remove(ids) }
            },
            onFailure: { [weak self] error in
                guard let self else { return }
                Task { @MainActor in self.fail(error) }
            })
    }

    private func fail(_ error: any Error) {
        receiver.setRecording(false)
        phase = .failed(
            (error as? ARError)?.code == .cameraUnauthorized ? .cameraDenied : .session(ScanStore.describe(error)))
    }

    // MARK: Session

    func attach(_ view: ARView) {
        self.view = view
        view.session.delegate = receiver
        view.session.delegateQueue = receiver.queue
        view.scene.addAnchor(overlay)
        frameUpdates = view.scene.subscribe(to: SceneEvents.Update.self) { [weak self] event in
            self?.updateGlow(dt: event.deltaTime)
        }
        run(options: [.resetTracking, .removeExistingAnchors])
    }

    private func run(options: ARSession.RunOptions) {
        let configuration = ARWorldTrackingConfiguration()
        configuration.frameSemantics = [.sceneDepth]
        if ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) {
            configuration.sceneReconstruction = .mesh
        }
        configuration.environmentTexturing = .none
        view?.session.run(configuration, options: options)
    }

    func pause() {
        receiver.setRecording(false)
        view?.session.pause()
    }

    /// After a session failure: start over with an empty capture.
    func restart() {
        discard()
        run(options: [.resetTracking, .removeExistingAnchors, .resetSceneReconstruction])
    }

    // MARK: Recording

    func startRecording() {
        receiver.reset()
        clearOverlay()
        // The overlay should show only what this capture saw.
        run(options: [.resetSceneReconstruction])
        receiver.setRecording(true)
        phase = .recording
    }

    func stopRecording() {
        receiver.setRecording(false)
        phase = .reviewing
    }

    func keepScanning() {
        receiver.setRecording(true)
        phase = .recording
    }

    func discard() {
        receiver.setRecording(false)
        receiver.reset()
        clearOverlay()
        status.pointCount = 0
        phase = .ready
    }

    /// Writes the cloud to a temporary PLY file for upload.
    func export() async -> URL? {
        phase = .exporting
        let receiver = receiver!
        do {
            let url = try await Task.detached(priority: .userInitiated) {
                let data = try receiver.exportPLY()
                let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
                try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                let url = folder.appending(path: "capture.ply")
                try data.write(to: url, options: .atomic)
                return url
            }.value
            return url
        } catch {
            phase = .failed(.export(ScanStore.describe(error)))
            return nil
        }
    }

    func returnToReview() {
        phase = .reviewing
    }

    // MARK: Updates from the frame queue

    private func apply(_ status: CaptureStatus) {
        if self.status != status { self.status = status }
    }

    /// Covered surfaces as a fine white wireframe (as RoomPlan draws them): the camera image
    /// stays readable underneath, and the mesh density itself shows how well an area is scanned.
    private static let coverageMaterial: RealityKit.Material = {
        var material = UnlitMaterial(color: .white)
        material.blending = .transparent(opacity: 0.9)
        material.triangleFillMode = .lines
        return material
    }()

    /// Runs every rendered frame; only touches pieces whose brightness changed visibly.
    private func updateGlow(dt: TimeInterval) {
        let now = ProcessInfo.processInfo.systemUptime
        for (id, patch) in patches {
            let target = CoverageGlow.target(sinceRefined: now - patch.refined)
            let opacity = CoverageGlow.step(patch.opacity, toward: target, dt: dt)
            guard abs(opacity - patch.opacity) > 0.002 else { continue }
            patch.entity.components.set(OpacityComponent(opacity: opacity))
            patches[id]?.opacity = opacity
        }
    }

    private func show(_ patch: SurfacePatch) async {
        guard phase == .recording || phase == .reviewing, !patch.indices.isEmpty else { return }
        let generation = overlayGeneration
        var descriptor = MeshDescriptor(name: "coverage")
        descriptor.positions = MeshBuffers.Positions(patch.vertices)
        descriptor.primitives = .triangles(patch.indices)
        guard let mesh = try? await MeshResource(from: [descriptor]), generation == overlayGeneration else { return }
        let now = ProcessInfo.processInfo.systemUptime
        let entity: ModelEntity
        if let existing = patches[patch.id] {
            entity = existing.entity
            entity.model?.mesh = mesh
            patches[patch.id]?.refined = now
        } else {
            entity = ModelEntity(mesh: mesh, materials: [Self.coverageMaterial])
            entity.components.set(OpacityComponent(opacity: 0))
            patches[patch.id] = OverlayPatch(entity: entity, refined: now)
            overlay.addChild(entity)
        }
        entity.transform = Transform(matrix: patch.transform)
    }

    private func remove(_ ids: [UUID]) {
        for id in ids { patches.removeValue(forKey: id)?.entity.removeFromParent() }
    }

    private func clearOverlay() {
        overlayGeneration += 1
        for patch in patches.values { patch.entity.removeFromParent() }
        patches = [:]
    }
}
