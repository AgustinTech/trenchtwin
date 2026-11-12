import SwiftUI
import Testing

@testable import TrenchTwin

@Suite("Motion")
struct MotionTests {
    /// Sections that enter together follow each other closely and are all moving within a
    /// quarter of a second, however many there are, so a screen lands as one gesture.
    @Test func staggerIsShortAndCapped() {
        #expect(Motion.staggerDelay(0) == 0)
        #expect(abs(Motion.staggerDelay(1) - 0.05) < 1e-9)
        let delays = (0...20).map(Motion.staggerDelay)
        #expect(zip(delays, delays.dropFirst()).allSatisfy { $0 <= $1 })
        #expect(delays.allSatisfy { $0 <= 0.25 })
        #expect(Motion.staggerDelay(-3) == 0)
    }

    @Test func reduceMotionBecomesAFade() {
        #expect(Motion.resolved(Motion.smooth, reduceMotion: true) == Motion.fade)
        #expect(Motion.resolved(Motion.bouncy, reduceMotion: false) == Motion.bouncy)
    }
}
