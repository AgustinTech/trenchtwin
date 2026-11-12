import Foundation

/// Locale-aware number formatting for measurements ("1.50" in English, "1,50" in Spanish).
/// Values and units are formatted separately so the UI can set the unit smaller.
enum Fmt {
    static func number(_ value: Double, digits: Int) -> String {
        value.formatted(.number.precision(.fractionLength(digits)))
    }

    /// Metres with centimetre resolution, e.g. "1.50".
    static func metres(_ value: Double) -> String { number(value, digits: 2) }

    static func millimetres(_ value: Double) -> String { number(value, digits: 0) }

    /// "1.50 m" in one string, for accessibility labels and compact text.
    static func metresText(_ value: Double) -> String {
        Measurement(value: value, unit: UnitLength.meters).formatted(
            .measurement(width: .abbreviated, usage: .asProvided, numberFormatStyle: .number.precision(.fractionLength(2))))
    }

    /// Spoken form for VoiceOver ("1.50 metres").
    static func metresSpoken(_ value: Double) -> String {
        Measurement(value: value, unit: UnitLength.meters).formatted(
            .measurement(width: .wide, usage: .asProvided, numberFormatStyle: .number.precision(.fractionLength(2))))
    }

    static func volumeText(_ value: Double) -> String {
        Measurement(value: value, unit: UnitVolume.cubicMeters).formatted(
            .measurement(width: .abbreviated, usage: .asProvided, numberFormatStyle: .number.precision(.fractionLength(1))))
    }

    static func count(_ value: Int) -> String { value.formatted(.number) }

    /// QA values: their unit decides the precision.
    static func qaValue(_ value: Double, unit: String) -> String {
        switch unit {
        case "m": number(value, digits: 2) + " m"
        case "%": number(value, digits: 1) + " %"
        case "fraction": (value).formatted(.percent.precision(.fractionLength(0)))
        case "pts": number(value, digits: 0)
        case "count": number(value, digits: 0)
        case "pts/m²": number(value, digits: 0) + " pts/m²"
        default: number(value, digits: 2) + (unit.isEmpty ? "" : " \(unit)")
        }
    }
}
