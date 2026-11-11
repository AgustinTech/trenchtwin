import SwiftUI
import TrenchTwinKit

extension Color {
    /// sRGB hex such as 0xA2845E.
    init(hex: UInt32) {
        self.init(
            .sRGB, red: Double((hex >> 16) & 0xFF) / 255, green: Double((hex >> 8) & 0xFF) / 255,
            blue: Double(hex & 0xFF) / 255)
    }
}

extension PointLabel {
    /// Same colours as the engine's `LABEL_COLORS`, so the app, web viewer and report agree.
    var color: Color {
        switch self {
        case .unclassified: Color(hex: 0x8E8E93)
        case .ground: Color(hex: 0xA2845E)
        case .wall: Color(hex: 0xC7A27C)
        case .floor: Color(hex: 0x5E5CE6)
        case .utility: Color(hex: 0xFF9F0A)
        case .noise: Color(hex: 0xFF453A)
        }
    }

    var title: LocalizedStringResource {
        switch self {
        case .unclassified: "Unclassified"
        case .ground: "Ground"
        case .wall: "Walls"
        case .floor: "Floor"
        case .utility: "Pipes"
        case .noise: "Noise"
        }
    }
}

extension QAStatus {
    var tint: Color {
        switch self {
        case .pass: .green
        case .warn: .orange
        case .fail: .red
        }
    }

    var symbol: String {
        switch self {
        case .pass: "checkmark.seal.fill"
        case .warn: "exclamationmark.triangle.fill"
        case .fail: "xmark.octagon.fill"
        }
    }

    var title: LocalizedStringResource {
        switch self {
        case .pass: "Passed"
        case .warn: "Warning"
        case .fail: "Failed"
        }
    }
}

/// Spacing scale (points). Everything snaps to it.
enum Space {
    static let xs: CGFloat = 4
    static let s: CGFloat = 8
    static let m: CGFloat = 12
    static let l: CGFloat = 16
    static let xl: CGFloat = 24
    static let xxl: CGFloat = 32
}

/// Corner radii, concentric: inner radius = outer radius - padding.
enum Radius {
    static let card: CGFloat = 26
    static let inner: CGFloat = 14
}
