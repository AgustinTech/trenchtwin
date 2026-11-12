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

@Suite("A scan finishing in the list")
struct GlyphRevealTests {
    private let timeline = KeyframeTimeline(initialValue: GlyphReveal()) { GlyphReveal.finishing }

    /// The cut is traced first, from both rims down to the floor; the pipes come after it,
    /// one by one; and the whole moment is over in well under two seconds.
    @Test func theCutDrawsThenThePipesArrive() {
        let start = timeline.value(time: 0)
        #expect(start.cut == 0)
        #expect((0..<3).allSatisfy { start.ring($0) == 0 })

        let drawing = timeline.value(time: 0.3)
        #expect(drawing.cut > 0.3 && drawing.cut < 1)
        #expect((0..<3).allSatisfy { drawing.ring($0) == 0 })

        let arriving = timeline.value(time: 0.56)
        #expect(arriving.ring(0) > 0)
        #expect(arriving.ring(2) == 0)

        #expect(timeline.duration < 1.8)
        let end = timeline.value(time: timeline.duration + 0.01)
        #expect(abs(end.cut - 1) < 0.01)
        #expect((0..<3).allSatisfy { abs(end.ring($0) - 1) < 0.01 })
    }

    /// Only a successful finish is drawn in; a failure, a scan still running, or Reduce
    /// Motion shows the finished drawing straight away (the list cross-fades it).
    @Test func onlyASuccessIsDrawnIn() {
        let midway = timeline.value(time: 0.3)
        #expect(GlyphReveal.shown(midway, isAnalysing: false, revealsWhenDone: true, reduceMotion: false) == midway)
        #expect(GlyphReveal.shown(midway, isAnalysing: false, revealsWhenDone: false, reduceMotion: false) == GlyphReveal())
        #expect(GlyphReveal.shown(midway, isAnalysing: true, revealsWhenDone: true, reduceMotion: false) == GlyphReveal())
        #expect(GlyphReveal.shown(midway, isAnalysing: false, revealsWhenDone: true, reduceMotion: true) == GlyphReveal())
    }
}
