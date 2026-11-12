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
        let (scale, cx, groundY) = layout(in: rect)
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
            let shape = TrenchSectionShape(spec: spec)
            let (scale, cx, groundY) = shape.layout(in: rect)
            ZStack {
                SoilShape(spec: spec, rect: rect)
                    .fill(Color(hex: 0xA2845E).opacity(isAnalysing ? 0.12 : 0.22))
                shape
                    .stroke(tint, style: StrokeStyle(lineWidth: 2.5, lineCap: .round, lineJoin: .round))
                    .opacity(isAnalysing ? 0.45 : 1)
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
                    ScanSweep(reduceMotion: reduceMotion, tint: tint)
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

/// A soft horizontal band that sweeps down and up while work is in progress.
private struct ScanSweep: View {
    let reduceMotion: Bool
    let tint: Color

    var body: some View {
        if reduceMotion {
            // Progress must stay visible: a gentle pulse instead of movement.
            TimelineView(.animation) { context in
                let t = context.date.timeIntervalSinceReferenceDate
                Rectangle()
                    .fill(tint.opacity(0.12 + 0.08 * sin(t * 2)))
            }
        } else {
            TimelineView(.animation) { context in
                let t = context.date.timeIntervalSinceReferenceDate
                let phase = (sin(t * 2.2) + 1) / 2
                GeometryReader { proxy in
                    LinearGradient(
                        colors: [tint.opacity(0), tint.opacity(0.35), tint.opacity(0)],
                        startPoint: .top, endPoint: .bottom
                    )
                    .frame(height: proxy.size.height * 0.35)
                    .offset(y: proxy.size.height * 0.65 * phase)
                }
            }
        }
    }
}
