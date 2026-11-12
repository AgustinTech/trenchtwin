import CoreGraphics
import Testing

@testable import TrenchTwin

struct TrenchGlyphTests {
    /// The glyph lays the section out in an inset rect (more air above the ground than below),
    /// while SwiftUI hands the outline shape the whole frame. Both must agree, or the outline
    /// floats off the soil it is meant to trace.
    @Test func outlineUsesTheLayoutRectNotTheWholeFrame() {
        let spec = SectionShapeSpec(widthTop: 1.2, widthBottom: 0.9, depth: 1.5)
        let frame = CGRect(x: 0, y: 0, width: 180, height: 130)
        let inset = CGRect(x: 6, y: 14, width: 168, height: 108)
        let shape = TrenchSectionShape(spec: spec, frame: inset)
        let (scale, cx, groundY) = shape.layout(in: inset)
        let bounds = shape.path(in: frame).boundingRect
        #expect(abs(bounds.minY - groundY) < 0.001)
        #expect(abs(bounds.maxY - (groundY + 1.5 * scale)) < 0.001)
        #expect(abs(bounds.midX - cx) < 0.001)
    }

    /// The fine line traces the cut alone; the ground beside it is drawn apart, fainter. Leaving
    /// the shoulders out of the path must not move the cut, or it would drift off its ground.
    @Test func theCutAloneKeepsTheLayout() {
        let spec = SectionShapeSpec(widthTop: 1.03, widthBottom: 1.026, depth: 2.5)
        let rect = CGRect(x: 6, y: 14, width: 64, height: 42)
        let full = TrenchSectionShape(spec: spec, frame: rect)
        let cut = TrenchSectionShape(spec: spec, showsShoulders: false, frame: rect)
        let (scale, cx, groundY) = full.layout(in: rect)
        #expect(cut.layout(in: rect) == full.layout(in: rect))
        let bounds = cut.path(in: .zero).boundingRect
        #expect(abs(bounds.width - 1.03 * scale) < 0.001)
        #expect(abs(bounds.minY - groundY) < 0.001)
        #expect(abs(bounds.midX - cx) < 0.001)
    }

    /// Pipes are rings resting on the floor, clear of the walls and of each other, in a row
    /// thumbnail (76 x 64 pt) of a real scan and of the placeholder with three pipes.
    @Test(arguments: [
        (SectionShapeSpec(widthTop: 1.03, widthBottom: 1.026, depth: 2.5), 2),
        (SectionShapeSpec.placeholder, 3),
    ])
    func pipeRingsSitOnTheFloorBetweenTheWalls(spec: SectionShapeSpec, count: Int) {
        let rect = CGRect(x: 6, y: 14, width: 64, height: 42)
        let line: CGFloat = 1.25
        let section = TrenchSectionShape(spec: spec, frame: rect)
        let (scale, cx, groundY) = section.layout(in: rect)
        let floorY = groundY + spec.depth * scale
        let halfBottom = spec.widthBottom / 2 * scale
        let rings = section.pipeRings(count: count, lineWidth: line, in: rect)
        #expect(rings.count == count)
        for ring in rings {
            #expect(ring.width >= 3)  // still reads as a ring
            #expect(ring.minX - line / 2 > cx - halfBottom + line / 2)
            #expect(ring.maxX + line / 2 < cx + halfBottom - line / 2)
            #expect(ring.maxY + line / 2 <= floorY - line / 2)
            #expect(ring.maxY + line / 2 > floorY - line / 2 - 1.5)  // resting, not floating
        }
        for (a, b) in zip(rings, rings.dropFirst()) {
            #expect(a.maxX + line < b.minX)
        }
    }
}
