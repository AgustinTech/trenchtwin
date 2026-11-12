import SwiftUI
import TrenchTwinKit

/// Proportions of a trench cross-section, in metres.
nonisolated struct SectionShapeSpec: Equatable {
    var widthTop: Double
    var widthBottom: Double
    var depth: Double

    static let placeholder = SectionShapeSpec(widthTop: 1.0, widthBottom: 0.8, depth: 1.2)
}

/// Ground line with the trench cut into it, drawn to scale and fitted to the rect.
nonisolated struct TrenchSectionShape: Shape {
    var spec: SectionShapeSpec
    /// Ground shown on each side of the trench, as a fraction of the top width.
    var shoulder: Double = 0.35
    /// Whether the path runs along the ground beside the cut. Without it the path is the cut
    /// alone (walls and floor); the layout keeps the shoulders' room either way.
    var showsShoulders = true
    /// Rect to lay the section out in; nil uses the whole frame SwiftUI proposes.
    var frame: CGRect?

    var animatableData: AnimatablePair<Double, AnimatablePair<Double, Double>> {
        get { .init(spec.widthTop, .init(spec.widthBottom, spec.depth)) }
        set {
            spec.widthTop = newValue.first
            spec.widthBottom = newValue.second.first
            spec.depth = newValue.second.second
        }
    }

    /// Scale and origin that fit the section (plus shoulders) into `rect`.
    func layout(in rect: CGRect) -> (scale: CGFloat, centerX: CGFloat, groundY: CGFloat) {
        let totalWidth = spec.widthTop * (1 + 2 * shoulder)
        let scale = min(rect.width / totalWidth, rect.height / max(spec.depth, 0.01))
        let usedHeight = spec.depth * scale
        let groundY = rect.midY - usedHeight / 2
        return (scale, rect.midX, groundY)
    }

    func path(in rect: CGRect) -> Path {
        let (scale, cx, groundY) = layout(in: frame ?? rect)
        let halfTop = spec.widthTop / 2 * scale
        let halfBottom = spec.widthBottom / 2 * scale
        let floorY = groundY + spec.depth * scale
        let shoulderWidth = spec.widthTop * shoulder * scale
        var path = Path()
        if showsShoulders {
            path.move(to: CGPoint(x: cx - halfTop - shoulderWidth, y: groundY))
            path.addLine(to: CGPoint(x: cx - halfTop, y: groundY))
        } else {
            path.move(to: CGPoint(x: cx - halfTop, y: groundY))
        }
        path.addLine(to: CGPoint(x: cx - halfBottom, y: floorY))
        path.addLine(to: CGPoint(x: cx + halfBottom, y: floorY))
        path.addLine(to: CGPoint(x: cx + halfTop, y: groundY))
        if showsShoulders {
            path.addLine(to: CGPoint(x: cx + halfTop + shoulderWidth, y: groundY))
        }
        return path
    }

    /// Rects for up to three pipes drawn as rings of `lineWidth` resting on the floor: spread
    /// across it, clear of the walls and of each other, as large as the floor allows (4.5 pt
    /// radius at most, so a wide trench doesn't get balloons).
    func pipeRings(count: Int, lineWidth: CGFloat, in rect: CGRect) -> [CGRect] {
        let n = min(max(count, 0), 3)
        guard n > 0 else { return [] }
        let (scale, cx, groundY) = layout(in: rect)
        let floorY = groundY + spec.depth * scale
        let gap: CGFloat = 0.8  // between rings, in radii
        let room = spec.widthBottom * scale - 2 * (1.5 * lineWidth + 1.5)
        let r = min(max(room / (2 * CGFloat(n) + gap * CGFloat(n - 1)), 1.5), 4.5)
        let pitch = r * (2 + gap)
        let cy = floorY - lineWidth - 0.5 - r
        return (0..<n).map { i in
            let x = cx + (CGFloat(i) - CGFloat(n - 1) / 2) * pitch
            return CGRect(x: x - r, y: cy - r, width: 2 * r, height: 2 * r)
        }
    }
}

/// How far the finishing moment of a scan's thumbnail has got: the cut traced from its rims
/// (0...1) and each of up to three pipe rings arriving (0...1, a spring that overshoots).
nonisolated struct GlyphReveal: Equatable {
    var cut = 1.0
    var ring0 = 1.0
    var ring1 = 1.0
    var ring2 = 1.0

    func ring(_ i: Int) -> Double { [ring0, ring1, ring2][min(max(i, 0), 2)] }

    /// The moment an analysis finishes: the cut is traced from both rims down to the floor,
    /// then the pipes land on it one after another.
    @KeyframesBuilder<GlyphReveal>
    static var finishing: some Keyframes<GlyphReveal> {
        KeyframeTrack(\.cut) {
            MoveKeyframe(0)
            SpringKeyframe(1, spring: .smooth(duration: 0.6))
        }
        KeyframeTrack(\.ring0) { ringArrival(after: 0.45) }
        KeyframeTrack(\.ring1) { ringArrival(after: 0.52) }
        KeyframeTrack(\.ring2) { ringArrival(after: 0.59) }
    }

    @KeyframeTrackContentBuilder<Double>
    private static func ringArrival(after delay: Double) -> some KeyframeTrackContent<Double> {
        MoveKeyframe(0)
        LinearKeyframe(0, duration: delay)
        SpringKeyframe(1, spring: .bouncy(duration: 0.45))
    }

    /// What to draw: the reveal only while a successful finish plays it; otherwise the finished
    /// drawing (a running scan shows its scan pass, a failure no celebration, and Reduce Motion
    /// a cross-fade instead).
    static func shown(_ reveal: GlyphReveal, isAnalysing: Bool, revealsWhenDone: Bool, reduceMotion: Bool)
        -> GlyphReveal
    {
        isAnalysing || !revealsWhenDone || reduceMotion ? GlyphReveal() : reveal
    }
}

/// Thumbnail of a scan, drawn the way a section is on a drawing: the ground as a faint mass
/// and hairline, the cut to scale in one fine line, the pipes as rings on its floor. While the
/// analysis runs a scan pass traces the cut instead.
struct TrenchGlyph: View {
    var spec: SectionShapeSpec
    var pipes: Int = 0
    var isAnalysing = false
    /// Whether finishing draws the cut in and lands the pipes (not for a failed analysis).
    var revealsWhenDone = true
    var tint: Color = .primary

    static let lineWidth: CGFloat = 1.25

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        // Plays when the analysis stops running; at rest it shows the finished drawing.
        KeyframeAnimator(initialValue: GlyphReveal(), trigger: isAnalysing) { reveal in
            drawing(GlyphReveal.shown(
                reveal, isAnalysing: isAnalysing, revealsWhenDone: revealsWhenDone, reduceMotion: reduceMotion))
        } keyframes: { _ in
            GlyphReveal.finishing
        }
        .motion(Motion.smooth, value: spec)
        .accessibilityHidden(true)
    }

    private func drawing(_ reveal: GlyphReveal) -> some View {
        GeometryReader { proxy in
            // More room above than below, so the cut reads as a hole in the ground.
            let rect = CGRect(x: 6, y: 14, width: proxy.size.width - 12, height: proxy.size.height - 22)
            let cut = TrenchSectionShape(spec: spec, showsShoulders: false, frame: rect)
            let line = Self.lineWidth
            let style = StrokeStyle(lineWidth: isAnalysing ? 1 : line, lineCap: .round, lineJoin: .round)
            let ink = isAnalysing ? Color.primary.opacity(0.14) : tint
            ZStack {
                // The ground fades out at the sides and with depth, so it never reads as a box.
                ZStack {
                    SoilShape(spec: spec, rect: rect)
                        .fill(
                            LinearGradient(
                                colors: [.primary.opacity(isAnalysing ? 0.04 : 0.06), .primary.opacity(0)],
                                startPoint: .top, endPoint: .bottom))
                    GroundLine(spec: spec, rect: rect)
                        .stroke(Color.primary.opacity(0.2), lineWidth: 1)
                }
                .mask {
                    LinearGradient(
                        stops: [.init(color: .clear, location: 0), .init(color: .black, location: 0.14),
                                .init(color: .black, location: 0.86), .init(color: .clear, location: 1)],
                        startPoint: .leading, endPoint: .trailing)
                }
                // While analysing only a ghost of the cut shows; the scan pass traces it. The
                // path runs rim, floor, rim: tracing both ends inwards meets on the floor.
                cut.trim(from: 0, to: reveal.cut / 2).stroke(ink, style: style)
                cut.trim(from: 1 - reveal.cut / 2, to: 1).stroke(ink, style: style)
                let rings = cut.pipeRings(count: pipes, lineWidth: line, in: rect)
                ForEach(rings.indices, id: \.self) { i in
                    let arrival = reveal.ring(i)
                    Circle()
                        .stroke(Ink.orange, lineWidth: line)  // the "2 pipes" label's orange, legible on light tiles
                        .frame(width: rings[i].width, height: rings[i].height)
                        .scaleEffect(0.3 + 0.7 * arrival)
                        .opacity(min(1, 2 * arrival))
                        .position(x: rings[i].midX, y: rings[i].midY)
                }
                if isAnalysing {
                    ScanPass(spec: spec, rect: rect, reduceMotion: reduceMotion)
                }
            }
        }
    }
}

/// The ground around the trench: from the ground line to the bottom of the view, minus the cut.
private struct SoilShape: Shape {
    var spec: SectionShapeSpec
    var rect: CGRect

    nonisolated func path(in bounds: CGRect) -> Path {
        let section = TrenchSectionShape(spec: spec)
        let (scale, cx, groundY) = section.layout(in: rect)
        let halfTop = spec.widthTop / 2 * scale
        let halfBottom = spec.widthBottom / 2 * scale
        let floorY = groundY + spec.depth * scale
        var path = Path()
        path.move(to: CGPoint(x: bounds.minX, y: groundY))
        path.addLine(to: CGPoint(x: cx - halfTop, y: groundY))
        path.addLine(to: CGPoint(x: cx - halfBottom, y: floorY))
        path.addLine(to: CGPoint(x: cx + halfBottom, y: floorY))
        path.addLine(to: CGPoint(x: cx + halfTop, y: groundY))
        path.addLine(to: CGPoint(x: bounds.maxX, y: groundY))
        path.addLine(to: CGPoint(x: bounds.maxX, y: bounds.maxY))
        path.addLine(to: CGPoint(x: bounds.minX, y: bounds.maxY))
        path.closeSubpath()
        return path
    }
}

/// The ground surface on each side of the cut, from the edges of the view to the cut's rim.
private struct GroundLine: Shape {
    var spec: SectionShapeSpec
    var rect: CGRect

    nonisolated func path(in bounds: CGRect) -> Path {
        let (scale, cx, groundY) = TrenchSectionShape(spec: spec).layout(in: rect)
        let halfTop = spec.widthTop / 2 * scale
        var path = Path()
        path.move(to: CGPoint(x: bounds.minX, y: groundY))
        path.addLine(to: CGPoint(x: cx - halfTop, y: groundY))
        path.move(to: CGPoint(x: cx + halfTop, y: groundY))
        path.addLine(to: CGPoint(x: bounds.maxX, y: groundY))
        return path
    }
}

/// A LiDAR-style pass while the analysis runs: a fine scan line descends through the cut,
/// tracing the walls and leaving slice lines that fade behind it, then rests and starts again.
/// Monochrome on purpose, so it reads as measuring rather than decoration.
private struct ScanPass: View {
    let spec: SectionShapeSpec
    let rect: CGRect
    let reduceMotion: Bool

    /// Seconds for one pass from the ground line to the floor, and for the fade after it.
    private static let pass = 1.9
    private static let rest = 0.7

    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        TimelineView(.animation) { context in
            Canvas { gc, _ in
                draw(in: &gc, time: context.date.timeIntervalSinceReferenceDate)
            }
        }
    }

    private func draw(in gc: inout GraphicsContext, time: Double) {
        let (scale, cx, groundY) = TrenchSectionShape(spec: spec).layout(in: rect)
        let depth = CGFloat(spec.depth) * scale
        let halfTop = CGFloat(spec.widthTop) / 2 * scale
        let halfBottom = CGFloat(spec.widthBottom) / 2 * scale
        let shoulder = CGFloat(spec.widthTop) * TrenchSectionShape(spec: spec).shoulder * scale
        func walls(at y: CGFloat) -> (left: CGFloat, right: CGFloat) {
            let half = halfTop + (halfBottom - halfTop) * (y - groundY) / max(depth, 1)
            return (cx - half, cx + half)
        }

        // Ease-in-out sine down the cut, then everything fades out together. Under Reduce
        // Motion nothing travels: the finished trace breathes so progress stays visible.
        let fade: Double
        let progress: Double
        if reduceMotion {
            progress = 1
            fade = 0.7 + 0.3 * sin(time * 2)
        } else {
            let t = time.truncatingRemainder(dividingBy: Self.pass + Self.rest)
            progress = min(t / Self.pass, 1)
            let resting = max(0, t - Self.pass) / Self.rest
            fade = 1 - resting * resting * (3 - 2 * resting)
        }
        let y = groundY + depth * CGFloat((1 - cos(.pi * progress)) / 2)
        let ink = Color.primary

        // Slices already scanned: brightest just behind the line, settling to a faint hatch.
        let spacing = min(max(depth / 12, 3), 6)
        var sliceY = groundY + spacing
        while sliceY < y - 1 {
            let (left, right) = walls(at: sliceY)
            let behind = Double((y - sliceY) / max(depth, 1))
            var line = Path()
            line.move(to: CGPoint(x: left + 2, y: sliceY))
            line.addLine(to: CGPoint(x: right - 2, y: sliceY))
            gc.stroke(line, with: .color(ink.opacity((0.10 + 0.45 * exp(-behind * 6)) * fade)), lineWidth: 0.6)
            sliceY += spacing
        }

        // The walls traced so far, from the ground line down to the scan line.
        let top = walls(at: groundY)
        let (left, right) = walls(at: y)
        var traced = Path()
        traced.move(to: CGPoint(x: top.left - shoulder, y: groundY))
        traced.addLine(to: CGPoint(x: top.left, y: groundY))
        traced.addLine(to: CGPoint(x: left, y: y))
        traced.move(to: CGPoint(x: top.right + shoulder, y: groundY))
        traced.addLine(to: CGPoint(x: top.right, y: groundY))
        traced.addLine(to: CGPoint(x: right, y: y))
        gc.stroke(
            traced, with: .color(ink.opacity(0.8 * fade)),
            style: StrokeStyle(lineWidth: 1.5, lineCap: .round, lineJoin: .round))

        // The scan line with a soft halo, and the two points where it meets the walls.
        var line = Path()
        line.move(to: CGPoint(x: left, y: y))
        line.addLine(to: CGPoint(x: right, y: y))
        let hits = [CGPoint(x: left, y: y), CGPoint(x: right, y: y)]
        let halo = colorScheme == .dark ? 0.5 : 0.2
        gc.drawLayer { layer in
            layer.addFilter(.blur(radius: 3))
            layer.stroke(line, with: .color(ink.opacity(halo * fade)), lineWidth: 3)
            for hit in hits {
                layer.fill(Path(ellipseIn: CGRect(x: hit.x - 4, y: hit.y - 4, width: 8, height: 8)),
                    with: .color(ink.opacity(halo * fade)))
            }
        }
        gc.stroke(line, with: .color(ink.opacity(0.95 * fade)), lineWidth: 1.2)
        for hit in hits {
            gc.fill(Path(ellipseIn: CGRect(x: hit.x - 2, y: hit.y - 2, width: 4, height: 4)),
                with: .color(ink.opacity(fade)))
        }
    }
}
