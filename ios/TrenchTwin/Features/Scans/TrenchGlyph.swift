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
        path.move(to: CGPoint(x: cx - halfTop - shoulderWidth, y: groundY))
        path.addLine(to: CGPoint(x: cx - halfTop, y: groundY))
        path.addLine(to: CGPoint(x: cx - halfBottom, y: floorY))
        path.addLine(to: CGPoint(x: cx + halfBottom, y: floorY))
        path.addLine(to: CGPoint(x: cx + halfTop, y: groundY))
        path.addLine(to: CGPoint(x: cx + halfTop + shoulderWidth, y: groundY))
        return path
    }
}

/// Thumbnail of a scan: its real cross-section proportions, the pipes as dots, and a
/// sweeping scan line while the analysis runs.
struct TrenchGlyph: View {
    var spec: SectionShapeSpec
    var pipes: Int = 0
    var isAnalysing = false
    var tint: Color = .accentColor

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        GeometryReader { proxy in
            // More room above than below, so the cut reads as a hole in the ground.
            let rect = CGRect(x: 6, y: 14, width: proxy.size.width - 12, height: proxy.size.height - 22)
            let shape = TrenchSectionShape(spec: spec, frame: rect)
            let (scale, cx, groundY) = shape.layout(in: rect)
            ZStack {
                SoilShape(spec: spec, rect: rect)
                    .fill(Color(hex: 0xA2845E).opacity(isAnalysing ? 0.12 : 0.22))
                // While analysing only a ghost of the outline shows; the scan pass traces it.
                shape
                    .stroke(
                        isAnalysing ? AnyShapeStyle(Color.primary.opacity(0.14)) : AnyShapeStyle(tint),
                        style: StrokeStyle(lineWidth: isAnalysing ? 1.5 : 2.5, lineCap: .round, lineJoin: .round))
                // Pipes resting near the floor, spaced across the bottom width.
                let floorY = groundY + spec.depth * scale
                let r = max(3, min(spec.widthBottom * scale / 8, 7))
                ForEach(0..<min(pipes, 3), id: \.self) { i in
                    let span = spec.widthBottom * scale * 0.5
                    let x = pipes == 1 ? cx : cx - span / 2 + span * CGFloat(i) / CGFloat(min(pipes, 3) - 1)
                    Circle()
                        .fill(PointLabel.utility.color)
                        .frame(width: r * 2, height: r * 2)
                        .position(x: x, y: floorY - r - 3)
                }
                if isAnalysing {
                    ScanPass(spec: spec, rect: rect, reduceMotion: reduceMotion)
                }
            }
        }
        .motion(Motion.smooth, value: spec)
        .accessibilityHidden(true)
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
