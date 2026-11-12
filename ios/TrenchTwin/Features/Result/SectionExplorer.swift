import Charts
import SwiftUI
import TrenchTwinKit

/// Pick a station on the long profile and read the trench across at that point: the
/// measured points, ground and floor levels, widths, depth and any pipes in the slice.
struct SectionExplorer: View {
    let scanID: String
    let analysis: Analysis
    @Binding var station: Double
    var client: APIClient?

    @State private var slice: SectionSlice?
    @State private var sliceError: String?

    private var sections: [CrossSection] { analysis.geometry.sections }

    /// Stored section nearest to the chosen station; the API answers with the same one.
    private var current: CrossSection? {
        sections.min { abs($0.station - station) < abs($1.station - station) }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: Space.m) {
            if let current {
                SectionCanvas(section: current, pipes: slice?.station == current.station ? slice?.utilities ?? [] : [])
                    .frame(height: 220)
                    // Labels on a to-scale drawing with fixed margins; the same figures follow
                    // as text that scales without limit.
                    .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                    .accessibilityElement()
                    .accessibilityLabel("Cross-section at \(Fmt.metresSpoken(current.station))")
                    .accessibilityValue(
                        Text(
                            "Depth \(Fmt.metresSpoken(current.depth)), top width \(Fmt.metresSpoken(current.topWidth)), bottom width \(Fmt.metresSpoken(current.bottomWidth))"
                        ))
                AdaptiveStack(spacing: Space.l) {
                    InlineMetric(title: "Depth", value: Fmt.metresText(current.depth))
                    InlineMetric(title: "Top", value: Fmt.metresText(current.topWidth))
                    InlineMetric(title: "Bottom", value: Fmt.metresText(current.bottomWidth))
                    Spacer(minLength: 0)
                    InlineMetric(title: "Station", value: Fmt.metresText(current.station))
                }
            }
            ProfileScrubber(analysis: analysis, station: $station, snapStations: sections.map(\.station))
                .frame(height: 96)
            if let sliceError {
                Text(sliceError).font(.footnote).foregroundStyle(.secondary)
            }
        }
        .card()
        .task(id: current?.station) {
            guard let client, let target = current?.station else { return }
            do {
                slice = try await client.section(scanID: scanID, station: target)
                sliceError = nil
            } catch {
                sliceError = ScanStore.describe(error)
            }
        }
    }
}

/// The section drawn to scale (equal metres on both axes), like a drawing sheet.
struct SectionCanvas: View {
    let section: CrossSection
    var pipes: [SectionSlice.Pipe]

    var body: some View {
        Canvas { context, size in
            let pts = section.points.compactMap { $0.count >= 2 ? CGPoint(x: $0[0], y: $0[1]) : nil }
            // Margins in points, so labels never clip whatever the trench's size.
            let topPad = 34.0, bottomPad = 10.0, sidePad = 76.0
            let depthSpan = max(section.groundZ - section.floorZ, 0.1)
            let scale = min(
                (size.height - topPad - bottomPad) / depthSpan,
                (size.width - 2 * sidePad) / max(section.topWidth, 0.1))
            let halfSpan = size.width / 2 / scale
            let cx = size.width / 2
            let groundY = topPad + (size.height - topPad - bottomPad - depthSpan * scale) / 2
            func map(_ x: Double, _ z: Double) -> CGPoint {
                CGPoint(x: cx + x * scale, y: groundY + (section.groundZ - z) * scale)
            }
            let pt = 1 / scale  // one point, in metres
            // Measured points.
            var dots = Path()
            for p in pts where abs(p.x) <= halfSpan {
                let q = map(p.x, p.y)
                dots.addEllipse(in: CGRect(x: q.x - 1.1, y: q.y - 1.1, width: 2.2, height: 2.2))
            }
            context.fill(dots, with: .color(.secondary.opacity(0.55)))

            // Ground and floor levels.
            let accent = Color.accentColor
            var ground = Path()
            ground.move(to: map(-halfSpan, section.groundZ))
            ground.addLine(to: map(halfSpan, section.groundZ))
            context.stroke(ground, with: .color(PointLabel.ground.color), style: StrokeStyle(lineWidth: 1.5, dash: [5, 4]))
            var floor = Path()
            floor.move(to: map(-section.bottomWidth / 2, section.floorZ))
            floor.addLine(to: map(section.bottomWidth / 2, section.floorZ))
            context.stroke(floor, with: .color(PointLabel.floor.color), lineWidth: 2.5)

            // Depth dimension on the right of the trench.
            let dimX = section.topWidth / 2 + 18 * pt
            var depth = Path()
            depth.move(to: map(dimX, section.groundZ))
            depth.addLine(to: map(dimX, section.floorZ))
            for z in [section.groundZ, section.floorZ] {
                depth.move(to: map(dimX - 5 * pt, z))
                depth.addLine(to: map(dimX + 5 * pt, z))
            }
            context.stroke(depth, with: .color(accent), lineWidth: 1.2)
            context.draw(
                Text(Fmt.metresText(section.depth)).font(.caption2.weight(.semibold)).foregroundStyle(accent),
                at: map(dimX + 7 * pt, (section.groundZ + section.floorZ) / 2), anchor: .leading)

            // Top width dimension above ground.
            let dimZ = section.groundZ + 14 * pt
            var width = Path()
            width.move(to: map(-section.topWidth / 2, dimZ))
            width.addLine(to: map(section.topWidth / 2, dimZ))
            for x in [-section.topWidth / 2, section.topWidth / 2] {
                width.move(to: map(x, dimZ - 5 * pt))
                width.addLine(to: map(x, dimZ + 5 * pt))
            }
            context.stroke(width, with: .color(accent), lineWidth: 1.2)
            context.draw(
                Text(Fmt.metresText(section.topWidth)).font(.caption2.weight(.semibold)).foregroundStyle(accent),
                at: map(0, dimZ + 3 * pt), anchor: .bottom)

            // Pipes in this slice.
            for pipe in pipes {
                let c = map(pipe.offset, pipe.z)
                let r = max(pipe.radius * scale, 3)
                let circle = Path(ellipseIn: CGRect(x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r))
                context.fill(circle, with: .color(PointLabel.utility.color.opacity(0.85)))
                context.draw(
                    Text(pipe.id).font(.caption2.weight(.bold)).foregroundStyle(Ink.orange),
                    at: CGPoint(x: c.x, y: c.y - r - 3), anchor: .bottom)
            }
        }
        .motion(Motion.fade, value: section.station)
    }
}

/// Depth along the trench. Drag across it to move the section; it snaps to the stored
/// sections with a light tick, so every stop is a real measurement.
struct ProfileScrubber: View {
    let analysis: Analysis
    @Binding var station: Double
    var snapStations: [Double]

    private struct Sample: Identifiable {
        var id: Double { station }
        var station: Double
        var depth: Double
    }

    private var samples: [Sample] {
        let p = analysis.geometry.profile
        return zip(p.stations, p.depth).compactMap { s, d in d.isFinite ? Sample(station: s, depth: d) : nil }
    }

    var body: some View {
        Chart {
            ForEach(samples) { s in
                AreaMark(x: .value("Station", s.station), y: .value("Depth", -s.depth))
                    .foregroundStyle(
                        .linearGradient(
                            colors: [PointLabel.floor.color.opacity(0.05), PointLabel.floor.color.opacity(0.35)],
                            startPoint: .top, endPoint: .bottom))
                    .interpolationMethod(.monotone)
                LineMark(x: .value("Station", s.station), y: .value("Depth", -s.depth))
                    .foregroundStyle(PointLabel.floor.color)
                    .interpolationMethod(.monotone)
            }
            RuleMark(x: .value("Section", station))
                .foregroundStyle(Color.accentColor)
                .lineStyle(StrokeStyle(lineWidth: 2))
        }
        .chartYAxis {
            AxisMarks(position: .leading, values: .automatic(desiredCount: 3)) { value in
                AxisGridLine()
                AxisValueLabel {
                    if let d = value.as(Double.self) { Text("\(Fmt.number(0 - d, digits: 1)) m") }  // 0 - d avoids "-0"
                }
            }
        }
        .chartXScale(domain: 0...max(analysis.geometry.length, 0.1))
        .chartXAxis {
            let ticks = AxisTicks.along(length: analysis.geometry.length)
            AxisMarks(values: ticks.values) { value in
                AxisValueLabel {
                    if let s = value.as(Double.self) { Text("\(Fmt.number(s, digits: ticks.digits)) m") }
                }
            }
        }
        .chartOverlay { proxy in
            GeometryReader { geo in
                Rectangle().fill(.clear).contentShape(.rect)
                    .gesture(
                        DragGesture(minimumDistance: 0).onChanged { value in
                            guard let plot = proxy.plotFrame else { return }
                            let x = value.location.x - geo[plot].origin.x
                            guard let s: Double = proxy.value(atX: x) else { return }
                            let snapped = snapStations.min { abs($0 - s) < abs($1 - s) } ?? s
                            if snapped != station { station = snapped }
                        })
            }
        }
        .sensoryFeedback(.selection, trigger: station)
        .accessibilityElement()
        .accessibilityLabel("Section position")
        .accessibilityValue(Text(Fmt.metresSpoken(station)))
        .accessibilityAdjustableAction { direction in
            guard let i = snapStations.firstIndex(of: station) ?? snapStations.indices.first else { return }
            switch direction {
            case .increment: station = snapStations[min(i + 1, snapStations.count - 1)]
            case .decrement: station = snapStations[max(i - 1, 0)]
            @unknown default: break
            }
        }
    }
}

/// Stations to label along the long profile: about five round steps (1, 2 or 5 x 10^n m)
/// from the start to no further than `length`, and the decimals that tell them apart, so a
/// 0.7 m scan reads 0.0, 0.2, 0.4, 0.6 m rather than whole metres that all round to 0.
nonisolated enum AxisTicks {
    static func along(length: Double, count: Int = 5) -> (values: [Double], digits: Int) {
        guard length > 0, length.isFinite, count > 0 else { return ([0], 0) }
        let raw = length / Double(count)
        let magnitude = pow(10, floor(log10(raw)))
        let step = [1.0, 2, 5].map { $0 * magnitude }.first { $0 >= raw } ?? 10 * magnitude
        let last = Int((length / step + 1e-9).rounded(.down))
        let values = (0...last).map { Double($0) * step }
        return (values, max(0, Int(ceil(-log10(step) - 1e-9))))
    }
}
