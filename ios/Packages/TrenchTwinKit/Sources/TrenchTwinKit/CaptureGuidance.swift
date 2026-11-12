import Foundation
import simd

/// ARKit's tracking state, without depending on ARKit.
public enum TrackingQuality: Sendable, Equatable {
    case unavailable, initializing, relocalizing, excessiveMotion, insufficientFeatures, normal
}

/// What the person capturing should do next. The app turns these into words and symbols.
public enum CaptureHint: Sendable, Equatable {
    case startTracking, relocalize, slowDown, lowDetail, moveCloser, moveBack, ready, scanning, full

    /// Something is wrong and the person needs to change what they're doing.
    public var isWarning: Bool {
        switch self {
        case .ready, .scanning, .full: false
        default: true
        }
    }
}

public enum CaptureGuidance {
    /// Faster than a slow walk blurs the depth and tears the tracking.
    public static let maxSpeed: Float = 0.8
    /// Where the LiDAR is accurate enough for a trench: closer clips, farther gets noisy.
    public static let depthRange: ClosedRange<Float> = 0.4...3.0

    /// The single most useful hint, most urgent first.
    public static func hint(
        tracking: TrackingQuality, speed: Float, medianDepth: Float?, isRecording: Bool, isFull: Bool
    ) -> CaptureHint {
        if isFull { return .full }
        switch tracking {
        case .unavailable, .initializing: return .startTracking
        case .relocalizing: return .relocalize
        case .excessiveMotion: return .slowDown
        case .insufficientFeatures: return .lowDetail
        case .normal: break
        }
        if isRecording, speed > maxSpeed { return .slowDown }
        guard let medianDepth, medianDepth <= depthRange.upperBound else { return .moveCloser }
        if medianDepth < depthRange.lowerBound { return .moveBack }
        return isRecording ? .scanning : .ready
    }
}

/// Keeps a hint on screen until a different one has held for `hold` seconds, so the words
/// don't flicker when a reading hovers around a threshold.
public struct HintDebouncer: Sendable {
    public let hold: TimeInterval
    public private(set) var current: CaptureHint?
    private var candidate: (hint: CaptureHint, since: TimeInterval)?

    public init(hold: TimeInterval = 0.6) {
        self.hold = hold
    }

    @discardableResult
    public mutating func update(_ hint: CaptureHint, at time: TimeInterval) -> CaptureHint {
        guard let shown = current else {
            current = hint
            return hint
        }
        if hint == shown {
            candidate = nil
        } else if let candidate, candidate.hint == hint {
            if time - candidate.since >= hold {
                current = hint
                self.candidate = nil
            }
        } else {
            candidate = (hint, time)
        }
        return current ?? hint
    }
}

/// Smoothed camera speed in metres per second.
public struct MotionMeter: Sendable {
    /// Time constant of the smoothing, in seconds.
    public let smoothing: TimeInterval
    public private(set) var speed: Float = 0
    private var last: (position: SIMD3<Float>, time: TimeInterval)?

    public init(smoothing: TimeInterval = 0.3) {
        self.smoothing = smoothing
    }

    @discardableResult
    public mutating func update(position: SIMD3<Float>, time: TimeInterval) -> Float {
        defer { last = (position, time) }
        guard let last else { return speed }
        let dt = time - last.time
        // A long gap means frames were missing (an interruption): start over.
        guard dt > 0, dt < 1 else {
            speed = 0
            return speed
        }
        let instant = simd_distance(position, last.position) / Float(dt)
        let alpha = Float(1 - exp(-dt / smoothing))
        speed += (instant - speed) * alpha
        return speed
    }
}
