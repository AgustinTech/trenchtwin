import SwiftUI
import Testing
import TrenchTwinKit
import UIKit

@testable import TrenchTwin

@Suite("Capture wording")
@MainActor
struct CaptureWordingTests {
    nonisolated static let hints: [CaptureHint] = [
        .startTracking, .relocalize, .slowDown, .lowDetail, .moveCloser, .moveBack, .ready, .scanning, .full,
    ]

    /// A misspelt symbol renders as nothing, and only on a device with LiDAR would anyone see it.
    @Test(arguments: hints)
    func everyHintHasARealSymbol(hint: CaptureHint) {
        #expect(UIImage(systemName: hint.symbol) != nil, "\(hint.symbol)")
    }

    @Test(arguments: [
        "camera.metering.unknown", "circle.dotted.circle", "checkmark.circle.fill", "arrow.counterclockwise",
    ])
    func captureScreenSymbolsExist(name: String) {
        #expect(UIImage(systemName: name) != nil)
    }

    @Test func hintsAreDistinctAndShort() {
        let titles = Self.hints.map { String(localized: $0.title) }
        #expect(Set(titles).count == titles.count)
        // The pill sits over the camera feed: two lines at most on a phone.
        #expect(titles.allSatisfy { $0.count <= 60 })
    }

    nonisolated static let focusStates: [TrenchFocus.State] = [.searching, .unsure, .focused, .off]

    @Test(arguments: focusStates)
    func everyFocusStateHasARealSymbol(state: TrenchFocus.State) {
        #expect(UIImage(systemName: state.symbol) != nil, "\(state.symbol)")
    }

    @Test func focusStatesReadDifferently() {
        let titles = Self.focusStates.map { String(localized: $0.title) }
        #expect(Set(titles).count == titles.count)
    }
}

@Suite("Coverage overlay")
struct CoverageGlowTests {
    typealias Glow = CoverageGlow

    /// Opacity after `seconds` of 60 Hz frames heading for `target`.
    func run(from start: Float, toward target: Float, seconds: Double) -> Float {
        var value = start
        for _ in 0..<Int(seconds * 60) { value = Glow.step(value, toward: target, dt: 1.0 / 60) }
        return value
    }

    /// A patch ARKit has just added fades in over a few frames instead of popping on.
    @Test func newPatchesFadeIn() {
        #expect(Glow.step(0, toward: 1, dt: 1.0 / 60) < 0.2)
        #expect(run(from: 0, toward: 1, seconds: 0.5) > 0.95)
    }

    /// ARKit refines a patch at most every `patchInterval`; one in view must stay lit between
    /// refinements instead of flickering, and go calm once the camera has moved on.
    @Test func refinedPatchesStayLitThenSettle() {
        #expect(Glow.target(sinceRefined: FrameReceiver.patchInterval * 1.2) == 1)
        #expect(Glow.target(sinceRefined: 2) == Glow.settled)
        let soon = run(from: 1, toward: Glow.settled, seconds: 0.2)
        let later = run(from: 1, toward: Glow.settled, seconds: 5)
        #expect(soon > 0.6)
        #expect(abs(later - Glow.settled) < 0.01)
        #expect(Glow.settled > 0.15 && Glow.settled < 0.5)
    }

    /// Smoothing never overshoots, so lines never flash brighter or dimmer than intended.
    @Test(arguments: [(Float(0), Float(1)), (1, 0.3), (0.3, 1)])
    func smoothingDoesNotOvershoot(start: Float, target: Float) {
        var value = start
        for _ in 0..<600 {
            value = Glow.step(value, toward: target, dt: 1.0 / 60)
            #expect(value >= min(start, target) - 0.0001 && value <= max(start, target) + 0.0001)
        }
    }
}

@Suite("Capture haptics")
@MainActor
struct CaptureHapticsTests {
    @Test(arguments: CaptureWordingTests.hints.filter(\.isWarning))
    func everyWarningIsFelt(hint: CaptureHint) {
        #expect(CaptureHint.feedback(from: .scanning, to: hint) == .warning)
    }

    @Test func aFullCaptureIsASuccess() {
        #expect(CaptureHint.feedback(from: .scanning, to: .full) == .success)
    }

    /// Back on target after a warning is one soft tick; ordinary changes stay silent, since the
    /// shutter already plays start and stop.
    @Test func backOnTargetIsASoftTick() {
        let tick = SensoryFeedback.impact(flexibility: .soft, intensity: 0.6)
        #expect(CaptureHint.feedback(from: .moveCloser, to: .scanning) == tick)
        #expect(CaptureHint.feedback(from: .startTracking, to: .ready) == tick)
        #expect(CaptureHint.feedback(from: .ready, to: .scanning) == nil)
        #expect(CaptureHint.feedback(from: .scanning, to: .ready) == nil)
    }
}

@Suite("Capture controls")
@MainActor
struct CaptureControlsTests {
    /// As in the Camera app, recording leaves only what it needs: the shutter, the time, and a
    /// way to start over once there is something to lose. Close comes back when it stops.
    @Test func recordingKeepsOnlyWhatItNeeds() {
        let recording = CaptureChrome(phase: .recording, pointCount: 12_000)
        #expect(!recording.showsClose)
        #expect(recording.showsTimer)
        #expect(recording.showsStartOver)
        #expect(recording.showsReadouts)

        let justStarted = CaptureChrome(phase: .recording, pointCount: 0)
        #expect(!justStarted.showsStartOver)
        #expect(!justStarted.showsReadouts)

        let ready = CaptureChrome(phase: .ready, pointCount: 0)
        #expect(ready.showsClose)
        #expect(!ready.showsTimer)
        #expect(!ready.showsStartOver)
        #expect(!ready.showsReadouts)

        let reviewing = CaptureChrome(phase: .reviewing, pointCount: 12_000)
        #expect(reviewing.showsClose)
        #expect(!reviewing.showsTimer)
    }

    /// The ring around the shutter is the room left in the capture: a plain white ring before
    /// recording, as in the Camera app, then the share used, never past full.
    @Test func theShutterRingShowsTheRoomUsed() {
        #expect(ShutterButton.ringProgress(fill: 0.4, isRecording: false) == 1)
        #expect(ShutterButton.ringProgress(fill: 0.4, isRecording: true) == 0.4)
        #expect(ShutterButton.ringProgress(fill: 1.7, isRecording: true) == 1)
        #expect(ShutterButton.ringProgress(fill: -0.2, isRecording: true) == 0)
        #expect(ShutterButton.ringProgress(fill: .nan, isRecording: true) == 0)
    }

    /// The recording time reads like the Camera app's, with fixed-width digits so it doesn't jiggle.
    @Test func theTimerReadsMinutesAndSeconds() {
        #expect(RecordingTimer.text(seconds: 0) == "00:00")
        #expect(RecordingTimer.text(seconds: 72) == "01:12")
    }
}

@Suite("PLY export")
struct PLYFileTests {
    /// Default names carry the date, whose "/" and ":" can't go in a file name.
    @Test func theFileIsNamedAfterTheCaptureAndIsAPLY() throws {
        let receiver = FrameReceiver(
            onStatus: { _ in }, onCloud: { _ in }, onPatch: { _ in }, onRemovePatches: { _ in }, onFailure: { _ in })
        let url = try PLYFile(receiver: receiver, name: "Trench 12/11/2026, 08:40").write()
        defer { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }
        #expect(url.lastPathComponent == "Trench 12-11-2026, 08-40.ply")
        let header = String(decoding: try Data(contentsOf: url).prefix(200), as: UTF8.self)
        #expect(header.hasPrefix("ply\n"))
        #expect(header.contains("element vertex 0"))
    }
}
