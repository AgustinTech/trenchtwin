import ARKit
import Combine
import RealityKit
import SwiftUI
import TrenchTwinKit
import UniformTypeIdentifiers

/// Drives one LiDAR capture: the AR session, recording, the live view and the export.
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
    /// Where recording started, pinned to the world.
    @ObservationIgnored private var startPoint: SIMD3<Float>?
    /// Where the start of the capture is on screen, or `nil` while it is out of view.
    private(set) var startMarker: CGPoint?
    /// The trench's outline on screen, in runs of points in front of the camera.
    private(set) var trenchOutline: [[CGPoint]] = []
    /// Points the focused capture keeps, or `nil` when no trench is held at review.
    private(set) var focusedPointCount: Int?
    /// At review: send only the trench and the ground around it.
    var keepsOnlyTrench = true

    /// Points the review would send.
    var pointsToSend: Int {
        keepsOnlyTrench ? focusedPointCount ?? status.pointCount : status.pointCount
    }

    /// Capture needs a LiDAR Scanner (iPhone Pro and iPad Pro); the Simulator has none.
    static var isSupported: Bool {
        ARWorldTrackingConfiguration.isSupported && ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
    }

    @ObservationIgnored private weak var view: ARView?
    @ObservationIgnored private var frameUpdates: (any Cancellable)?
    @ObservationIgnored private var hasPostProcess = false
    @ObservationIgnored private var receiver: FrameReceiver!
    /// The live wireframe and point cloud over the camera image; `nil` without Metal.
    @ObservationIgnored private let renderer = CloudRenderer(capacity: FrameReceiver.capacity)

    init() {
        receiver = FrameReceiver(
            onStatus: { [weak self] status in
                guard let self else { return }
                Task { @MainActor in self.apply(status) }
            },
            onCloud: { [renderer] delta in renderer?.apply(delta) },
            onPatch: { [renderer] patch in renderer?.setPatch(patch) },
            onRemovePatches: { [renderer] ids in renderer?.removePatches(ids) },
            onFailure: { [weak self] error in
                guard let self else { return }
                Task { @MainActor in self.fail(error) }
            })
    }

    private func fail(_ error: any Error) {
        setRecording(false)
        phase = .failed(
            (error as? ARError)?.code == .cameraUnauthorized ? .cameraDenied : .session(ScanStore.describe(error)))
    }

    // MARK: Session

    func attach(_ view: ARView) {
        self.view = view
        view.session.delegate = receiver
        view.session.delegateQueue = receiver.queue
        frameUpdates = view.scene.subscribe(to: SceneEvents.Update.self) { [weak self, weak view] _ in
            guard let self, let view else { return }
            if let renderer, !hasPostProcess {
                // On the first frame, not before: RealityKit's setter traps if the scene's camera
                // isn't fully set up yet (seen in the Simulator with a camera added just before).
                // Not main-actor: RealityKit decides which thread renders.
                view.renderCallbacks.postProcess = { @Sendable context in renderer.draw(context) }
                hasPostProcess = true
            }
            renderer?.setCamera(view.cameraTransform.matrix)
            updateStartMarker(in: view)
            updateTrenchOutline(in: view)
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
        setRecording(false)
        view?.session.pause()
    }

    /// After a session failure: start over with an empty capture.
    func restart() {
        discard()
        run(options: [.resetTracking, .removeExistingAnchors, .resetSceneReconstruction])
    }

    // MARK: Trench focus

    func acceptTrench() {
        receiver.acceptTrench()
    }

    func recordEverything() {
        receiver.recordEverything()
    }

    func resumeDetection() {
        receiver.resumeDetection()
    }

    // MARK: Recording

    func startRecording() {
        receiver.reset()
        clearOverlay()
        // The overlay should show only what this capture saw.
        run(options: [.resetSceneReconstruction])
        setRecording(true)
        phase = .recording
    }

    func stopRecording() {
        setRecording(false)
        receiver.setFocusFrozen(true)
        phase = .reviewing
        let receiver = receiver!
        Task {
            focusedPointCount = await Task.detached(priority: .userInitiated) {
                receiver.focusedPointCount()
            }.value
        }
    }

    func keepScanning() {
        receiver.setFocusFrozen(false)
        focusedPointCount = nil
        setRecording(true)
        phase = .recording
    }

    func discard() {
        setRecording(false)
        receiver.reset()
        receiver.resetFocus()
        clearOverlay()
        status.pointCount = 0
        focusedPointCount = nil
        keepsOnlyTrench = true
        phase = .ready
    }

    private func setRecording(_ isRecording: Bool) {
        receiver.setRecording(isRecording)
        renderer?.setRecording(isRecording)
    }

    /// Under Reduce Motion the scan wave stays still.
    func setReducesMotion(_ reduces: Bool) {
        renderer?.setAnimatesWave(!reduces)
    }

    /// Writes the cloud to a temporary PLY file for upload.
    func export() async -> URL? {
        phase = .exporting
        let receiver = receiver!
        let focused = keepsOnlyTrench
        do {
            let url = try await Task.detached(priority: .userInitiated) {
                try PLYFile(receiver: receiver, name: "capture", focused: focused).write()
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

    /// The cloud as a PLY file for other software, written when a share destination asks for it.
    func plyFile(name: String) -> PLYFile {
        PLYFile(receiver: receiver, name: name, focused: keepsOnlyTrench)
    }

    // MARK: Updates from the frame queue

    private func apply(_ status: CaptureStatus) {
        if self.status != status { self.status = status }
        renderer?.setAim(status.aim)
        if phase == .recording, startPoint == nil { startPoint = status.aim }
    }

    /// Keeps the start marker on its point in the world as the camera moves.
    private func updateStartMarker(in view: ARView) {
        var marker: CGPoint?
        if let startPoint {
            let camera = view.cameraTransform.matrix
            let forward = -SIMD3(camera.columns.2.x, camera.columns.2.y, camera.columns.2.z)
            let toPoint = startPoint - SIMD3(camera.columns.3.x, camera.columns.3.y, camera.columns.3.z)
            // `project` also maps points behind the camera; only show it ahead.
            if simd_dot(toPoint, forward) > 0.1, let p = view.project(startPoint),
                view.bounds.insetBy(dx: -24, dy: -24).contains(p)
            {
                marker = p
            }
        }
        switch (marker, startMarker) {
        case (nil, nil): return
        case (let new?, let old?) where abs(new.x - old.x) < 0.5 && abs(new.y - old.y) < 0.5: return
        default: startMarker = marker
        }
    }

    /// Keeps the trench's outline on the ground as the camera moves.
    private func updateTrenchOutline(in view: ARView) {
        var runs: [[CGPoint]] = []
        let outline = status.trench.outline
        if phase == .ready || phase == .recording, let first = outline.first {
            let camera = view.cameraTransform.matrix
            let forward = -SIMD3(camera.columns.2.x, camera.columns.2.y, camera.columns.2.z)
            let eye = SIMD3(camera.columns.3.x, camera.columns.3.y, camera.columns.3.z)
            var run: [CGPoint] = []
            for point in outline + [first] {
                // `project` also maps points behind the camera; a run stops there.
                if simd_dot(point - eye, forward) > 0.1, let p = view.project(point) {
                    run.append(p)
                } else {
                    if run.count > 1 { runs.append(run) }
                    run = []
                }
            }
            if run.count > 1 { runs.append(run) }
        }
        if runs != trenchOutline { trenchOutline = runs }
    }

    private func clearOverlay() {
        renderer?.reset()
        startPoint = nil
        startMarker = nil
    }
}

/// The captured cloud as a PLY file (TrenchTwin's frame: metres, z up).
nonisolated struct PLYFile: Transferable {
    let receiver: FrameReceiver
    let name: String
    /// Keep to the trench, if one is held.
    var focused = true

    /// Writes it to a new temporary folder and returns its URL.
    func write() throws -> URL {
        let data = try receiver.exportPLY(focused: focused)
        let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        // Dates in names can carry "/" or ":", which file names can't.
        let safe = name.components(separatedBy: CharacterSet(charactersIn: "/:\\")).joined(separator: "-")
        let url = folder.appending(path: "\(safe.isEmpty ? "capture" : safe).ply")
        try data.write(to: url, options: .atomic)
        return url
    }

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(exportedContentType: .ply) { file in SentTransferredFile(try file.write()) }
    }
}

extension UTType {
    nonisolated static let ply = UTType(filenameExtension: "ply", conformingTo: .data) ?? .data
}
