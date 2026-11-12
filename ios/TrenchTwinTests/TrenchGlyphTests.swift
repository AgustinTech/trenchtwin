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
}
