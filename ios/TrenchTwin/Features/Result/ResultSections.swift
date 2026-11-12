import SwiftUI
import TrenchTwinKit
import UIKit

/// The answer at a glance: did the trench pass, and if not, the one thing to look at first.
struct VerdictCard: View {
    let analysis: Analysis
    var onShowChecks: () -> Void

    private var worst: QACheck? {
        analysis.qa.filter { $0.status != .pass }.max { $0.status < $1.status }
    }

    private var counts: QACounts {
        QACounts(
            pass: analysis.qa.count { $0.status == .pass }, warn: analysis.qa.count { $0.status == .warn },
            fail: analysis.qa.count { $0.status == .fail })
    }

    var body: some View {
        Button(action: onShowChecks) {
            HStack(alignment: .top, spacing: Space.m) {
                Image(systemName: analysis.status.symbol)
                    .font(.title2)
                    .foregroundStyle(analysis.status.ink)
                    .frame(width: 44, height: 44)
                    .background(analysis.status.tint.opacity(0.14), in: .circle)
                    .symbolEffect(.bounce, value: analysis.status)
                VStack(alignment: .leading, spacing: Space.xs) {
                    headline
                        .font(.headline)
                        .foregroundStyle(.primary)
                    if let worst {
                        Text(worst.message)
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                            .multilineTextAlignment(.leading)
                    } else {
                        Text("Depth, widths, floor, cover and clearances are within your limits.")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                }
                Spacer(minLength: 0)
                Image(systemName: "chevron.right")
                    .font(.footnote.weight(.semibold))
                    .foregroundStyle(.tertiary)
                    .padding(.top, Space.xs)
            }
            .card()
        }
        .buttonStyle(PressableCardStyle())
        .accessibilityHint("Shows every QA check.")
    }

    private var headline: Text {
        let c = counts
        if c.fail > 0 { return Text("^[\(c.fail) check](inflect: true) failed") }
        if c.warn > 0 { return Text("^[\(c.warn) warning](inflect: true) to review") }
        return Text("All \(c.total) checks passed")
    }
}

/// Headline measurements, two per row (one per row at accessibility text sizes).
struct MetricsGrid: View {
    let geometry: TrenchGeometry
    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        if typeSize.isAccessibilitySize {
            VStack(spacing: Space.m) { depth; width; length; volume }
        } else {
            Grid(horizontalSpacing: Space.m, verticalSpacing: Space.m) {
                GridRow { depth; width }
                GridRow { length; volume }
            }
        }
    }

    private var depth: MetricTile {
        MetricTile(
            title: "Depth", symbol: "arrow.down.to.line", value: Fmt.metres(geometry.depthMean), unit: "m",
            detail: String(localized: "max \(Fmt.metresText(geometry.depthMax))"),
            accessibilityValue: Fmt.metresSpoken(geometry.depthMean))
    }

    private var width: MetricTile {
        MetricTile(
            title: "Width", symbol: "arrow.left.and.right", value: Fmt.metres(geometry.widthBottom), unit: "m",
            detail: String(localized: "top \(Fmt.metresText(geometry.widthTop))"),
            accessibilityValue: Fmt.metresSpoken(geometry.widthBottom))
    }

    private var length: MetricTile {
        MetricTile(
            title: "Length", symbol: "ruler", value: Fmt.metres(geometry.length), unit: "m",
            detail: String(localized: "slope \(Fmt.number(geometry.floorSlopePct, digits: 1)) %"),
            accessibilityValue: Fmt.metresSpoken(geometry.length))
    }

    private var volume: MetricTile {
        MetricTile(
            title: "Volume", symbol: "cube", value: Fmt.number(geometry.volume, digits: 1), unit: "m³",
            detail: String(localized: "excavated"),
            accessibilityValue: Fmt.volumeText(geometry.volume))
    }
}

/// Detected pipes; selecting one highlights it in the 3D model.
struct PipesList: View {
    let utilities: [Utility]
    @Binding var selection: String?
    var skipReason: Analysis.PipeSearchSkipReason?

    private var emptyText: LocalizedStringKey {
        switch skipReason {
        case nil: "No pipes found in this trench."
        case .openingCovered:
            "Pipe search was skipped: something covers the opening, like a ceiling, lid or plate, so this isn't an open trench."
        case .irregularFootprint:
            "Pipe search was skipped: the trench outline is too irregular to fit pipes reliably."
        case .unstated: "Pipe search was skipped. The QA checks below say why."
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            if utilities.isEmpty {
                Label(emptyText, systemImage: skipReason == nil ? "circle.dashed" : "exclamationmark.triangle")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            ForEach(Array(utilities.enumerated()), id: \.element.id) { index, pipe in
                if index > 0 { Divider().padding(.leading, 52) }
                Button {
                    selection = selection == pipe.id ? nil : pipe.id
                } label: {
                    PipeRow(pipe: pipe, isSelected: selection == pipe.id)
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(selection == pipe.id ? .isSelected : [])
                .accessibilityHint("Highlights the pipe in the 3D model.")
            }
        }
        .card()
        .sensoryFeedback(.selection, trigger: selection)
    }
}

private struct PipeRow: View {
    let pipe: Utility
    let isSelected: Bool
    @Environment(\.dynamicTypeSize) private var typeSize

    private var direction: LocalizedStringResource {
        pipe.crossingAngleDeg < 20 ? "Runs along the trench" : "Crosses at \(Int(pipe.crossingAngleDeg.rounded()))°"
    }

    var body: some View {
        AdaptiveStack(spacing: Space.m) {
            ZStack {
                Circle().fill(PointLabel.utility.color.opacity(isSelected ? 1 : 0.18))
                Text(pipe.id)
                    .font(.caption.weight(.bold))
                    // Black on the full pipe orange: white would read at 2:1.
                    .foregroundStyle(isSelected ? Color.black : Ink.orange)
            }
            .frame(width: 40, height: 40)
            // A two-character tag in a fixed disc: it stops growing before it overflows the disc.
            .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
            VStack(alignment: .leading, spacing: 2) {
                Text("Ø \(Fmt.millimetres(pipe.diameterMm)) mm")
                    .font(.headline)
                    .monospacedDigit()
                Text(direction)
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            VStack(alignment: typeSize.isAccessibilitySize ? .leading : .trailing, spacing: 2) {
                Text(Fmt.metresText(pipe.cover))
                    .font(.headline)
                    .monospacedDigit()
                Text("cover")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .layoutPriority(1)
        }
        .padding(.vertical, Space.s)
        .contentShape(.rect)
        .motion(Motion.snappy, value: isSelected)
    }
}

/// Every QA check, problems first, with the measured value against its limit.
struct QAChecksList: View {
    let checks: [QACheck]

    private var sorted: [QACheck] {
        checks.enumerated().sorted { a, b in
            a.element.status != b.element.status ? a.element.status > b.element.status : a.offset < b.offset
        }.map(\.element)
    }

    var body: some View {
        VStack(spacing: 0) {
            ForEach(Array(sorted.enumerated()), id: \.element.id) { index, check in
                if index > 0 { Divider().padding(.leading, 36) }
                HStack(alignment: .top, spacing: Space.m) {
                    Image(systemName: check.status.symbol)
                        .foregroundStyle(check.status.ink)
                        .frame(width: 24)
                        .accessibilityLabel(Text(check.status.title))
                    VStack(alignment: .leading, spacing: 2) {
                        AdaptiveStack(alignment: .firstTextBaseline, spacing: Space.s) {
                            Text(check.title)
                                .font(.subheadline.weight(.semibold))
                                .frame(maxWidth: .infinity, alignment: .leading)
                            if let value = check.value {
                                Text(Fmt.qaValue(value, unit: check.unit))
                                    .font(.subheadline)
                                    .monospacedDigit()
                                    .foregroundStyle(check.status == .pass ? .secondary : check.status.ink)
                                    // A figure must not wrap; the title can.
                                    .layoutPriority(1)
                            }
                        }
                        Text(limitLine(check))
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.vertical, Space.s)
                .accessibilityElement(children: .combine)
            }
        }
        .card()
    }

    /// The engine marks counts it only reports with the limit "informational".
    private func limitLine(_ check: QACheck) -> String {
        let limit =
            check.limit == "informational"
            ? String(localized: "For information") : String(localized: "Limit \(check.limit)")
        return check.status == .pass ? limit : "\(check.message) \(limit)."
    }
}

/// CAD, GIS, point cloud and report downloads, handed to the share sheet.
struct ExportsGrid: View {
    let scanID: String
    var client: APIClient?

    @State private var busy: ExportKind?
    @State private var shared: SharedFile?
    @Environment(\.dynamicTypeSize) private var typeSize
    @ScaledMetric(relativeTo: .body) private var iconWidth: CGFloat = 28
    @State private var error: String?

    struct SharedFile: Identifiable {
        let id = UUID()
        let url: URL
    }

    private static let items: [(ExportKind, LocalizedStringResource, String, LocalizedStringResource)] = [
        (.report, "Report", "doc.richtext", "HTML, printable"),
        (.dxf, "CAD drawing", "pencil.and.ruler", "DXF"),
        (.geojson, "GIS", "map", "GeoJSON"),
        (.classifiedLAZ, "Point cloud", "circle.grid.3x3", "Classified LAZ"),
        (.sections, "Sections", "tablecells", "CSV"),
        (.utilities, "Pipes", "circle.circle", "CSV"),
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: Space.m) {
            LazyVGrid(
                columns: Array(
                    repeating: GridItem(.flexible(), spacing: Space.m), count: typeSize.isAccessibilitySize ? 1 : 2),
                spacing: Space.m
            ) {
                ForEach(Self.items, id: \.0) { kind, title, symbol, format in
                    Button {
                        Task { await export(kind) }
                    } label: {
                        HStack(spacing: Space.s) {
                            ZStack {
                                if busy == kind {
                                    ProgressView()
                                } else {
                                    Image(systemName: symbol).font(.body.weight(.semibold))
                                }
                            }
                            .frame(width: iconWidth)
                            .foregroundStyle(Color.accentColor)
                            VStack(alignment: .leading, spacing: 0) {
                                Text(title).font(.subheadline.weight(.semibold)).foregroundStyle(.primary)
                                Text(format).font(.caption).foregroundStyle(.secondary)
                            }
                            Spacer(minLength: 0)
                        }
                        .padding(Space.m)
                        .frame(maxWidth: .infinity, minHeight: 56, alignment: .leading)
                        .background(Color(.secondarySystemGroupedBackground), in: .rect(cornerRadius: Radius.inner))
                    }
                    .buttonStyle(PressableCardStyle())
                    .disabled(busy != nil || client == nil)
                    .accessibilityHint("Downloads the file and opens the share sheet.")
                }
            }
            if let error {
                Text(error).font(.footnote).foregroundStyle(Ink.red)
            }
        }
        .sheet(item: $shared) { file in
            ShareSheet(items: [file.url]).presentationDetents([.medium, .large])
        }
    }

    private func export(_ kind: ExportKind) async {
        guard let client else { return }
        busy = kind
        defer { busy = nil }
        do {
            shared = SharedFile(url: try await client.download(kind, scanID: scanID))
            error = nil
        } catch {
            self.error = ScanStore.describe(error)
        }
    }
}

/// The system share sheet.
struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }

    func updateUIViewController(_ controller: UIActivityViewController, context: Context) {}
}
