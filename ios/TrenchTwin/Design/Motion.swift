import SwiftUI

/// Motion tokens (see .claude/skills/motion-system). Anything that moves in space uses a
/// spring, so a new gesture or state change takes over from the current velocity. Cubic
/// curves are kept for opacity and colour only. Under Reduce Motion every token becomes a
/// short cross-fade; progress indicators keep animating.
enum Motion {
    /// Default for layout and state changes: no overshoot.
    static let smooth = Animation.smooth(duration: 0.45)
    /// Taps and toggles: quick, with a hint of bounce.
    static let snappy = Animation.snappy(duration: 0.35)
    /// Celebratory moments only (a scan finishing).
    static let bouncy = Animation.bouncy(duration: 0.5)
    /// Opacity and colour fades; also the Reduce Motion replacement.
    static let fade = Animation.easeInOut(duration: 0.2)
    /// A slow, endless pulse for something still searching or loading (the capture reticle
    /// looking for a surface, the rows standing in while the list loads). Callers switch it off
    /// under Reduce Motion.
    static let pulse = Animation.easeInOut(duration: 0.9).repeatForever(autoreverses: true)

    static func resolved(_ animation: Animation, reduceMotion: Bool) -> Animation {
        reduceMotion ? fade : animation
    }

    /// Delay for the `order`-th of several sections entering together: 50 ms apart, and none
    /// waits more than 0.25 s, so a whole screen lands within about half a second.
    static func staggerDelay(_ order: Int) -> Double {
        min(Double(max(order, 0)) * 0.05, 0.25)
    }
}

/// `withAnimation` that honours Reduce Motion.
@MainActor
func withMotion<Result>(
    _ animation: Animation, reduceMotion: Bool, _ body: () throws -> Result
) rethrows -> Result {
    try withAnimation(Motion.resolved(animation, reduceMotion: reduceMotion), body)
}

private struct MotionModifier<V: Equatable>: ViewModifier {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let animation: Animation
    let value: V

    func body(content: Content) -> some View {
        content.animation(Motion.resolved(animation, reduceMotion: reduceMotion), value: value)
    }
}

extension View {
    /// `.animation(_:value:)` that honours Reduce Motion.
    func motion(_ animation: Animation, value: some Equatable) -> some View {
        modifier(MotionModifier(animation: animation, value: value))
    }
}

/// Insertion that rises and fades in; a plain fade under Reduce Motion.
struct RiseTransition: ViewModifier {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    func body(content: Content) -> some View {
        content.transition(
            reduceMotion
                ? .opacity
                : .asymmetric(
                    insertion: .offset(y: 12).combined(with: .opacity).combined(with: .scale(scale: 0.98)),
                    removal: .opacity))
    }
}

extension View {
    func riseTransition() -> some View { modifier(RiseTransition()) }
}

/// One of several sections entering together: it rises into place after the ones before it.
/// Under Reduce Motion it only fades in, all at once.
private struct StaggeredRise: ViewModifier {
    let order: Int
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var shown = false

    func body(content: Content) -> some View {
        content
            .opacity(shown ? 1 : 0)
            .offset(y: shown || reduceMotion ? 0 : 14)
            .onAppear {
                let animation = reduceMotion ? Motion.fade : Motion.smooth.delay(Motion.staggerDelay(order))
                withAnimation(animation) { shown = true }
            }
    }
}

/// Content that replaces other content in place (a status line becoming figures): the old
/// blurs out as the new sharpens in. A plain cross-fade under Reduce Motion.
private struct ReplaceTransition: ViewModifier {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    func body(content: Content) -> some View {
        content.transition(reduceMotion ? .opacity : AnyTransition(.blurReplace))
    }
}

extension View {
    func staggeredRise(_ order: Int) -> some View { modifier(StaggeredRise(order: order)) }
    func replaceTransition() -> some View { modifier(ReplaceTransition()) }
}
