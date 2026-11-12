import Foundation
import simd

/// A value that follows its goal with a critically damped spring (no overshoot). Setting a new
/// goal mid-flight keeps the current position and velocity, so motion is always interruptible.
nonisolated struct SpringValue: Equatable {
    var value: Double
    var velocity: Double = 0
    var goal: Double

    init(_ value: Double) {
        self.value = value
        self.goal = value
    }

    /// Advances by `dt` seconds. `response` is the perceptual duration (SwiftUI's `.smooth`).
    mutating func step(_ dt: Double, response: Double) {
        let omega = 2 * Double.pi / response
        // Exact solution of x'' = -ω²(x - g) - 2ω x' over dt, stable for any dt.
        let x0 = value - goal
        let decay = exp(-omega * dt)
        let c = velocity + omega * x0
        value = goal + (x0 + c * dt) * decay
        velocity = (c - omega * (x0 + c * dt)) * decay
    }

    /// Jumps to `target` with no motion.
    mutating func snap(_ target: Double) {
        value = target
        goal = target
        velocity = 0
    }

    var isSettled: Bool { abs(value - goal) < 1e-4 && abs(velocity) < 1e-4 }
}

/// Orbit camera for the trench model: drag to turn, pinch to zoom, release with inertia.
/// Angles in radians; yaw 0 looks along -z, pitch is the elevation above the horizon.
nonisolated struct OrbitCamera: Equatable {
    var yaw: SpringValue
    var pitch: SpringValue
    var distance: SpringValue
    private(set) var home: (yaw: Double, pitch: Double, distance: Double)
    private(set) var distanceRange: ClosedRange<Double>
    /// Trench size and lens, kept to re-frame when the view changes shape.
    private let extent: (length: Double, width: Double, depth: Double, verticalFOV: Double)
    static let pitchRange = 0.05...1.45
    /// Perceptual duration of every camera move.
    static let response = 0.45

    static func == (a: OrbitCamera, b: OrbitCamera) -> Bool {
        a.yaw == b.yaw && a.pitch == b.pitch && a.distance == b.distance
    }

    /// Frames a trench `length` × `width` × `depth` for a view with `aspect` = width / height.
    init(length: Double, width: Double, depth: Double, aspect: Double, verticalFOV: Double = 50) {
        let yaw = -0.42
        let pitch = 0.62
        // Horizontal extent of the trench as seen from the home angle, plus a margin.
        let span = abs(cos(yaw)) * length + abs(sin(yaw)) * (width + 1.5) + 1.2
        let hfov = 2 * atan(tan(verticalFOV * .pi / 360) * max(aspect, 0.3))
        let distance = max(span / 2 / tan(hfov / 2), depth * 3, 3)
        home = (yaw, pitch, distance)
        extent = (length, width, depth, verticalFOV)
        self.yaw = SpringValue(yaw)
        self.pitch = SpringValue(pitch)
        self.distance = SpringValue(distance)
        distanceRange = max(1.2, distance * 0.15)...(distance * 2.5)
    }

    /// Frames the trench for a view of a new shape, keeping how far the user has zoomed in.
    mutating func refit(aspect: Double, animated: Bool) {
        let fitted = OrbitCamera(
            length: extent.length, width: extent.width, depth: extent.depth, aspect: aspect,
            verticalFOV: extent.verticalFOV)
        let zoom = distance.goal / home.distance
        home = fitted.home
        distanceRange = fitted.distanceRange
        let target = (home.distance * zoom).clamped(to: distanceRange)
        if animated { distance.goal = target } else { distance.snap(target) }
    }

    /// Camera position relative to the target.
    var offset: SIMD3<Float> {
        let p = pitch.value
        let y = yaw.value
        let d = distance.value
        return SIMD3(Float(d * cos(p) * sin(y)), Float(d * sin(p)), Float(d * cos(p) * cos(y)))
    }

    var isSettled: Bool { yaw.isSettled && pitch.isSettled && distance.isSettled }

    // MARK: Gestures

    /// Direct manipulation: the camera follows the finger exactly.
    mutating func drag(by translation: CGSize, viewHeight: Double) {
        let radiansPerPoint = .pi / max(viewHeight, 200)
        let yawValue = yaw.value - Double(translation.width) * radiansPerPoint
        let pitchValue = (pitch.value + Double(translation.height) * radiansPerPoint).clamped(to: Self.pitchRange)
        yaw.snap(yawValue)
        pitch.snap(pitchValue)
    }

    /// On release, glide to where the gesture's velocity projects, like a scroll view.
    mutating func release(velocity: CGSize, viewHeight: Double, inertia: Bool) {
        guard inertia else { return }
        let radiansPerPoint = .pi / max(viewHeight, 200)
        // Projection used by UIScrollView's normal deceleration: v * r / (1 - r), r = 0.998/ms.
        let projection = 0.998 / (1 - 0.998) / 1000
        yaw.velocity = -Double(velocity.width) * radiansPerPoint
        pitch.velocity = Double(velocity.height) * radiansPerPoint
        yaw.goal = yaw.value + yaw.velocity * projection
        pitch.goal = (pitch.value + pitch.velocity * projection).clamped(to: Self.pitchRange)
    }

    mutating func zoom(scale: Double, from start: Double) {
        distance.snap((start / max(scale, 0.01)).clamped(to: distanceRange))
    }

    /// Back to the opening view (animated unless `animated` is false).
    mutating func reset(animated: Bool) {
        // Take the short way round.
        let turns = ((yaw.value - home.yaw) / (2 * .pi)).rounded()
        let homeYaw = home.yaw + turns * 2 * .pi
        if animated {
            yaw.goal = homeYaw
            pitch.goal = home.pitch
            distance.goal = home.distance
        } else {
            yaw.snap(homeYaw)
            pitch.snap(home.pitch)
            distance.snap(home.distance)
        }
    }

    mutating func step(_ dt: Double) {
        yaw.step(dt, response: Self.response)
        pitch.step(dt, response: Self.response)
        distance.step(dt, response: Self.response)
    }
}

extension Comparable {
    nonisolated func clamped(to range: ClosedRange<Self>) -> Self { min(max(self, range.lowerBound), range.upperBound) }
}
