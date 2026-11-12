import SwiftUI
import TrenchTwinKit

/// One scan's digital twin: 3D model, verdict, measurements, sections, pipes, QA and exports.
struct ResultView: View {
    let scanID: String

    @Environment(ScanStore.self) private var store
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var scan: Scan?
    @State private var points: PointBuffer?
    @State private var loadError: String?
    @State private var selectedPipe: String?
    @State private var station: Double = 0
    @State private var hiddenLabels: Set<PointLabel> = [.noise]
    /// The 3D view grows in place to fill the screen: one RealityView, one camera.
    @State private var isExpanded = false
    /// Height from below the navigation bar to the bottom edge, and the home-indicator inset.
    @State private var stage = (height: 0.0, bottomInset: 0.0)

    private var summary: Scan? { scan ?? store.scan(id: scanID) }

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: Space.l) {
                    if let analysis = scan?.analysis {
                        // Each section rises in after the one above it (see staggeredRise).
                        content(analysis, proxy: proxy)
                    } else if let loadError {
                        ContentUnavailableView(
                            "Can’t open this trench", systemImage: "exclamationmark.icloud", description: Text(loadError))
                    } else if summary?.status == .failed {
                        ContentUnavailableView(
                            "Analysis failed", systemImage: "exclamationmark.triangle",
                            description: Text(summary?.error ?? ""))
                    } else {
                        ProcessingHero(isAnalysing: summary.map { !$0.isFinished } ?? true)
                    }
                }
                .padding(.horizontal, Space.l)
                .padding(.bottom, Space.xxl)
                .motion(Motion.smooth, value: scan?.analysis != nil)
            }
            .scrollDisabled(isExpanded)
            .onScrollGeometryChange(for: [Double].self) { geo in
                // The container is the area inside the bars; the stage runs on under the home indicator.
                [geo.containerSize.height + geo.contentInsets.bottom, geo.contentInsets.bottom]
            } action: { _, size in
                stage = (size[0], size[1])
            }
        }
        .background(Color(.systemGroupedBackground))
        .navigationTitle(summary?.name ?? "")
        .navigationBarTitleDisplayMode(.inline)
        .task { await load() }
    }

    @ViewBuilder
    private func content(_ analysis: Analysis, proxy: ScrollViewProxy) -> some View {
        // The card keeps its place in the layout; the 3D stage in its overlay grows over the
        // content below, so expanding never re-creates the RealityView or loses the camera.
        Color.clear
            .frame(height: Self.cardHeight)
            .overlay(alignment: .top) { sceneStage(analysis, proxy: proxy) }
            .zIndex(1)
            .id("scene")
            .staggeredRise(0)

        Group {
            VerdictCard(analysis: analysis) {
                withMotion(Motion.smooth, reduceMotion: reduceMotion) { proxy.scrollTo("qa", anchor: .top) }
            }
            .staggeredRise(1)

            MetricsGrid(geometry: analysis.geometry)
                .staggeredRise(2)

            SectionTitle(title: "Cross-section", trailing: String(localized: "drag the profile"))
                .staggeredRise(3)
            SectionExplorer(scanID: scanID, analysis: analysis, station: $station, client: store.client)
                .staggeredRise(3)

            SectionTitle(title: "Pipes", trailing: analysis.utilities.isEmpty ? nil : Fmt.count(analysis.utilities.count))
                .staggeredRise(4)
            PipesList(
                utilities: analysis.utilities, selection: $selectedPipe,
                pipeSearchSkipped: scan?.metrics?.pipeFittingSkipped ?? false
            )
            .staggeredRise(4)

            SectionTitle(title: "QA checks", trailing: Fmt.count(analysis.qa.count))
                .id("qa")
                .staggeredRise(5)
            QAChecksList(checks: analysis.qa)
                .staggeredRise(5)

            SectionTitle(title: "Export")
                .staggeredRise(6)
            ExportsGrid(scanID: scanID, client: store.client)
                .staggeredRise(6)

            Text(provenance(analysis))
                .font(.footnote)
                .foregroundStyle(.secondary)
                .padding(.horizontal, Space.xs)
                .staggeredRise(6)
        }
        .accessibilityHidden(isExpanded)
    }

    private static let cardHeight = 360.0

    private func sceneStage(_ analysis: Analysis, proxy: ScrollViewProxy) -> some View {
        ZStack(alignment: .bottomLeading) {
            TrenchSceneView(
                analysis: analysis, points: points, selectedPipe: $selectedPipe, station: station,
                hiddenLabels: hiddenLabels, isExpanded: isExpanded)
            if points == nil {
                ProgressView("Loading points…")
                    .font(.footnote)
                    .padding(Space.m)
                    .background(.regularMaterial, in: .capsule)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            LayerLegend(hidden: $hiddenLabels)
                .padding(Space.m)
                .padding(.bottom, isExpanded ? stage.bottomInset : 0)
        }
        .frame(height: isExpanded ? max(stage.height, Self.cardHeight) : Self.cardHeight)
        .background(Color(.secondarySystemGroupedBackground))
        .clipShape(.rect(cornerRadius: isExpanded ? 0 : Radius.card, style: .continuous))
        .overlay(alignment: .topTrailing) {
            Button {
                setExpanded(!isExpanded, proxy: proxy)
            } label: {
                Image(systemName: isExpanded ? "arrow.down.right.and.arrow.up.left" : "arrow.up.left.and.arrow.down.right")
                    .font(.body.weight(.semibold))
                    .contentTransition(.symbolEffect(.replace))
                    .frame(width: 44, height: 44)
            }
            .buttonStyle(.glass)
            .buttonBorderShape(.circle)
            .padding(Space.m)
            .accessibilityLabel(isExpanded ? "Collapse 3D view" : "Expand 3D view")
        }
        // Edge to edge when expanded: undo the page's side margins.
        .padding(.horizontal, isExpanded ? -Space.l : 0)
        .accessibilityAction(.escape) { if isExpanded { setExpanded(false, proxy: proxy) } }
    }

    private func setExpanded(_ expanded: Bool, proxy: ScrollViewProxy) {
        withMotion(Motion.smooth, reduceMotion: reduceMotion) {
            isExpanded = expanded
            if expanded { proxy.scrollTo("scene", anchor: .top) }
        }
    }

    private func provenance(_ analysis: Analysis) -> String {
        let n = scan?.nPoints.map(Fmt.count) ?? "–"
        return String(
            localized:
                "Measured by TrenchTwin \(analysis.version) from \(n) points. Accuracy is validated on synthetic scans only; check critical dimensions on site."
        )
    }

    /// Follows the analysis if it is still running, then loads the result and the points.
    private func load() async {
        guard let client = store.client else {
            loadError = String(localized: "Set the server address first.")
            return
        }
        do {
            if summary?.isFinished != true {
                for try await update in client.updates(scanID: scanID) where update.isFinished {
                    if update.status == .failed { scan = update; return }
                }
            }
            let detail = try await client.scan(id: scanID)
            if let analysis = detail.analysis {
                let sections = analysis.geometry.sections
                station = sections.isEmpty ? analysis.geometry.length / 2 : sections[sections.count / 2].station
            }
            withMotion(Motion.smooth, reduceMotion: reduceMotion) { scan = detail }
            if detail.status == .done {
                let buffer = try await client.points(scanID: scanID, maxPoints: 250_000)
                withMotion(Motion.fade, reduceMotion: reduceMotion) { points = buffer }
            }
        } catch is CancellationError {
        } catch {
            loadError = ScanStore.describe(error)
        }
    }
}

/// Class toggles over the 3D model; colour plus name, never colour alone.
struct LayerLegend: View {
    @Binding var hidden: Set<PointLabel>
    private let labels: [PointLabel] = [.ground, .wall, .floor, .utility]

    var body: some View {
        HStack(spacing: Space.xs) {
            ForEach(labels, id: \.self) { label in
                let isOn = !hidden.contains(label)
                Button {
                    if isOn { hidden.insert(label) } else { hidden.remove(label) }
                } label: {
                    HStack(spacing: 5) {
                        Circle().fill(label.color).frame(width: 8, height: 8).opacity(isOn ? 1 : 0.3)
                        Text(label.title).font(.caption.weight(.semibold))
                    }
                    .padding(.horizontal, Space.s)
                    .padding(.vertical, 6)
                    .foregroundStyle(isOn ? .primary : .secondary)
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(isOn ? .isSelected : [])
                .accessibilityHint(isOn ? "Hides this layer." : "Shows this layer.")
                .accessibilityShowsLargeContentViewer()
            }
        }
        .padding(3)
        // Four chips over a fixed-size 3D card: like a tab bar, it stops growing and offers
        // the large content viewer (long press) instead.
        .dynamicTypeSize(...DynamicTypeSize.xLarge)
        .glassEffect(.regular, in: .capsule)
        .sensoryFeedback(.selection, trigger: hidden)
    }
}

/// Shown while the server is still analysing.
struct ProcessingHero: View {
    var isAnalysing: Bool

    var body: some View {
        // The system's empty-state layout; the symbol pulses while it works (any symbol can).
        // A progress indicator, so it keeps going under Reduce Motion like the system's own.
        ContentUnavailableView {
            Label {
                Text(isAnalysing ? "Analysing the trench…" : "Loading results…")
            } icon: {
                Image(systemName: AppSymbol.analysing)
                    .symbolEffect(.pulse, options: .repeating)
            }
        } description: {
            if isAnalysing {
                Text("Fitting walls and floor, searching for pipes and running the QA checks.")
            }
        }
        .padding(.top, Space.xxl)
        .accessibilityElement(children: .combine)
    }
}
