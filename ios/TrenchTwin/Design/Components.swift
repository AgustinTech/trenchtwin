import SwiftUI
import TrenchTwinKit

/// Card surface used across the app: grouped-secondary fill, continuous corners.
struct CardBackground: ViewModifier {
    var padding: CGFloat = Space.l

    func body(content: Content) -> some View {
        content
            .padding(padding)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                Color(.secondarySystemGroupedBackground), in: .rect(cornerRadius: Radius.card, style: .continuous))
    }
}

extension View {
    func card(padding: CGFloat = Space.l) -> some View { modifier(CardBackground(padding: padding)) }
}

/// A figure with its unit set smaller and quieter, Health-app style. Measurements read this
/// way everywhere, from the capture screen to the result: SF Pro Rounded, fixed-width digits.
struct MetricValue: View {
    let value: String
    let unit: String
    var font: Font = .system(.title, design: .rounded, weight: .semibold)
    var unitFont: Font = .subheadline.weight(.medium)

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 3) {
            Text(value)
                .font(font)
                .monospacedDigit()
                .contentTransition(.numericText())
            Text(unit)
                .font(unitFont)
                .foregroundStyle(.secondary)
        }
    }
}

/// One headline measurement in the result grid.
struct MetricTile: View {
    let title: LocalizedStringResource
    let symbol: String
    let value: String
    let unit: String
    var detail: String?
    var accessibilityValue: String

    var body: some View {
        VStack(alignment: .leading, spacing: Space.s) {
            Label {
                Text(title)
            } icon: {
                Image(systemName: symbol)
            }
            .font(.subheadline.weight(.semibold))
            .foregroundStyle(.secondary)
            MetricValue(value: value, unit: unit)
            if let detail {
                Text(detail)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .monospacedDigit()
            }
        }
        .card()
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text(title))
        .accessibilityValue(Text(accessibilityValue + (detail.map { ", \($0)" } ?? "")))
    }
}

/// Capsule showing a QA status with its symbol (colour is never the only cue).
struct StatusBadge: View {
    let status: QAStatus
    var label: Text?

    var body: some View {
        Label {
            label ?? Text(status.title)
        } icon: {
            Image(systemName: status.symbol)
        }
        .font(.caption.weight(.semibold))
        .padding(.horizontal, Space.s)
        .padding(.vertical, Space.xs)
        .foregroundStyle(status.ink)
        .background(status.tint.opacity(0.14), in: .capsule)
    }
}

/// Section title used inside scroll views.
struct SectionTitle: View {
    let title: LocalizedStringResource
    var trailing: String?

    var body: some View {
        AdaptiveStack(alignment: .firstTextBaseline) {
            Text(title)
                .font(.title3.weight(.semibold))
                .accessibilityAddTraits(.isHeader)
            Spacer(minLength: 0)
            if let trailing {
                Text(trailing)
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, Space.xs)
        .padding(.top, Space.s)
    }
}

extension QACounts {
    /// Worst status present.
    var worst: QAStatus { fail > 0 ? .fail : warn > 0 ? .warn : .pass }

    /// "2 failed", "1 warning" or "All 12 passed", for badges.
    var summary: Text {
        if fail > 0 { return Text("^[\(fail) failed](inflect: true)") }
        if warn > 0 { return Text("^[\(warn) warning](inflect: true)") }
        return Text("All \(total) passed")
    }
}

/// A row that turns into a leading-aligned column at accessibility text sizes, where
/// side-by-side text would otherwise break mid-word.
struct AdaptiveStack<Content: View>: View {
    var alignment: VerticalAlignment = .center
    var spacing: CGFloat?
    @ViewBuilder var content: Content
    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        let layout =
            typeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: spacing))
            : AnyLayout(HStackLayout(alignment: alignment, spacing: spacing))
        layout { content }
    }
}

/// Small labelled length for rows: caption on top, the figure below in the result's style.
struct InlineMetric: View {
    let title: LocalizedStringResource
    let metres: Double

    var body: some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(title)
                .font(.caption2.weight(.medium))
                .foregroundStyle(.secondary)
                .textCase(.uppercase)
            MetricValue(
                value: Fmt.metres(metres), unit: "m", font: .system(.subheadline, design: .rounded, weight: .semibold),
                unitFont: .caption.weight(.medium))
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text(title))
        .accessibilityValue(Fmt.metresSpoken(metres))
    }
}
