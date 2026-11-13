import SwiftUI
import TrenchTwinKit

/// One scan in the list: an SF Symbol for where it stands, its name and the headline figures.
struct ScanRow: View {
    let scan: Scan
    /// Side of the symbol tile; the loading rows use it too, so nothing jumps when they're replaced.
    static let tileSide: CGFloat = 56
    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    /// Analysing, a finished 3D model, or a failed analysis.
    static func symbol(for status: ScanStatus) -> String {
        switch status {
        case .queued, .processing: AppSymbol.analysing
        case .done: AppSymbol.model
        case .failed: AppSymbol.failed
        }
    }

    /// At accessibility text sizes side-by-side figures break mid-word, so everything stacks.
    private var stacks: Bool { typeSize.isAccessibilitySize }

    var body: some View {
        AdaptiveStack(spacing: Space.l) {
            // Pulses while the server works, then the system swaps in the finished symbol.
            Image(systemName: Self.symbol(for: scan.status))
                .font(.title2)
                .symbolRenderingMode(.hierarchical)
                .foregroundStyle(scan.status == .done ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
                .symbolEffect(.pulse, options: .repeating, isActive: !scan.isFinished)
                .contentTransition(reduceMotion ? .opacity : .symbolEffect(.replace))
                .frame(width: Self.tileSide, height: Self.tileSide)
                .background(Color(.tertiarySystemFill), in: .rect(cornerRadius: Radius.inner, style: .continuous))
                .accessibilityHidden(true)

            VStack(alignment: .leading, spacing: Space.xs) {
                AdaptiveStack(alignment: .firstTextBaseline, spacing: Space.xs) {
                    Text(scan.name)
                        .font(.headline)
                        .lineLimit(stacks ? 3 : 1)
                    if !stacks { Spacer(minLength: Space.s) }
                    // Re-rendered every minute so "2 minutes ago" doesn't go stale on screen.
                    TimelineView(.everyMinute) { _ in
                        Text(scan.createdAt, format: .relative(presentation: .named))
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                }
                // "Analysing…" turns into the figures in place when the analysis finishes.
                Group { detail }.replaceTransition()
            }
        }
        .card(padding: Space.m)
        .contentShape(.rect(cornerRadius: Radius.card))
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder private var detail: some View {
        switch scan.status {
        case .queued, .processing:
            Label("Analysing…", systemImage: AppSymbol.analysing)
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .symbolEffect(.variableColor.iterative, options: .repeating)
        case .failed:
            Label(scan.error ?? String(localized: "Analysis failed"), systemImage: "exclamationmark.circle")
                .font(.subheadline)
                .foregroundStyle(Ink.red)
                .lineLimit(2)
        case .done:
            if let m = scan.metrics {
                AdaptiveStack(spacing: stacks ? Space.s : Space.l) {
                    InlineMetric(title: "Depth", value: Fmt.metresText(m.depthMeanM))
                    InlineMetric(title: "Width", value: Fmt.metresText(m.widthBottomM ?? m.widthTopM ?? 0))
                    InlineMetric(title: "Length", value: Fmt.metresText(m.lengthM))
                }
                .padding(.top, 2)
            }
            AdaptiveStack(spacing: Space.s) {
                if let counts = scan.metrics?.qaCounts {
                    StatusBadge(status: counts.worst, label: counts.summary)
                } else if let status = scan.qaStatus {
                    StatusBadge(status: status)
                }
                if let m = scan.metrics, m.utilities > 0 {
                    Label {
                        Text("^[\(m.utilities) pipe](inflect: true)")
                    } icon: {
                        Image(systemName: "circle.circle")
                    }
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Ink.orange)
                }
            }
            .padding(.top, 2)
        }
    }
}

/// A cloud being sent to the server, with determinate progress.
struct UploadRow: View {
    let job: UploadJob
    var onRetry: () -> Void
    var onDismiss: () -> Void

    var body: some View {
        HStack(spacing: Space.l) {
            ZStack {
                switch job.phase {
                case .uploading(let fraction):
                    ProgressRing(fraction: fraction)
                case .failed:
                    Image(systemName: "exclamationmark.icloud.fill")
                        .font(.title2)
                        .foregroundStyle(Ink.red)
                }
            }
            .frame(width: 76, height: 64)
            .background(Color(.tertiarySystemFill), in: .rect(cornerRadius: Radius.inner, style: .continuous))

            VStack(alignment: .leading, spacing: Space.xs) {
                Text(job.name).font(.headline).lineLimit(1)
                switch job.phase {
                case .uploading(let fraction):
                    Text("Uploading \(fraction.formatted(.percent.precision(.fractionLength(0))))")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .monospacedDigit()
                        .contentTransition(.numericText())
                case .failed(let message):
                    Text(message).font(.subheadline).foregroundStyle(Ink.red).lineLimit(3)
                    HStack {
                        Button("Try Again", action: onRetry)
                        Button("Remove", role: .destructive, action: onDismiss)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
            }
            Spacer(minLength: 0)
        }
        .card(padding: Space.m)
        .accessibilityElement(children: .contain)
    }
}

/// Determinate circular progress that springs to each new value.
struct ProgressRing: View {
    var fraction: Double
    var lineWidth: CGFloat = 5

    var body: some View {
        ZStack {
            Circle().stroke(Color.accentColor.opacity(0.18), lineWidth: lineWidth)
            Circle()
                .trim(from: 0, to: max(0.02, fraction))
                .stroke(Color.accentColor, style: StrokeStyle(lineWidth: lineWidth, lineCap: .round))
                .rotationEffect(.degrees(-90))
        }
        .frame(width: 36, height: 36)
        .motion(Motion.smooth, value: fraction)
        .accessibilityElement()
        .accessibilityLabel("Upload progress")
        .accessibilityValue(Text(fraction.formatted(.percent.precision(.fractionLength(0)))))
    }
}
