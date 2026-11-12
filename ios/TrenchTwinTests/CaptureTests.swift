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
