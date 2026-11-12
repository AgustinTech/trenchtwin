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
}

@Suite("Coverage overlay")
struct CoverageGlowTests {
    typealias Glow = CaptureModel.CoverageGlow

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
