import ARKit
import RealityKit
import SwiftUI
import TrenchTwinKit

/// Full-screen capture. Devices without a LiDAR Scanner (and the Simulator) get the other
/// ways in: importing a cloud from another scanner, or the demo trench.
struct CaptureView: View {
    var onImport: (URL) -> Void
    var onDemo: () -> Void

    var body: some View {
        if CaptureModel.isSupported {
            LiDARCaptureView()
        } else {
            CaptureUnavailableView(onImport: onImport, onDemo: onDemo)
        }
    }
}

// MARK: - LiDAR capture

private struct LiDARCaptureView: View {
    @Environment(ScanStore.self) private var store
    @Environment(\.dismiss) private var dismiss
    @Environment(\.openURL) private var openURL
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var model = CaptureModel()
    @State private var name = LiDARCaptureView.defaultName()
    @State private var confirmDiscard = false
    @State private var confirmClose = false

    private var isReviewing: Binding<Bool> {
        Binding(
            get: { model.phase == .reviewing || model.phase == .exporting },
            set: { _ in })
    }

    var body: some View {
        ZStack {
            ARViewContainer(model: model)
                .ignoresSafeArea()
                .accessibilityHidden(true)

            TrenchOutlineLayer(model: model)

            StartMarkerLayer(model: model)

            CaptureHUD(
                phase: model.phase, status: model.status,
                onClose: { if model.status.pointCount > 0 { confirmClose = true } else { dismiss() } },
                onShutter: { if model.phase == .recording { model.stopRecording() } else { model.startRecording() } },
                onStartOver: { confirmDiscard = true },
                onSettings: openSettings, onRetry: retry, onDismiss: { dismiss() },
                onAcceptTrench: model.acceptTrench, onKeepEverything: model.recordEverything,
                onDetectTrench: model.resumeDetection)
        }
        // Over the camera, like the Camera app: dark glass and light text whatever the appearance.
        .environment(\.colorScheme, .dark)
        .persistentSystemOverlays(.hidden)
        .statusBarHidden()
        .sheet(isPresented: isReviewing) {
            CaptureReviewSheet(
                name: $name, keepsOnlyTrench: $model.keepsOnlyTrench, pointCount: model.pointsToSend,
                canFocus: model.focusedPointCount != nil, isExporting: model.phase == .exporting,
                plyFile: model.plyFile(name: name), onUpload: upload, onKeepScanning: model.keepScanning, onDiscard: model.discard)
        }
        .confirmationDialog("Discard this capture?", isPresented: $confirmDiscard, titleVisibility: .visible) {
            Button("Discard Capture", role: .destructive) { model.discard() }
        } message: {
            Text("The points recorded so far will be lost.")
        }
        .confirmationDialog("Close without saving?", isPresented: $confirmClose, titleVisibility: .visible) {
            Button("Discard and Close", role: .destructive) { dismiss() }
        } message: {
            Text("The points recorded so far will be lost.")
        }
        .sensoryFeedback(trigger: model.phase) { old, new in
            if case .failed = new { return .error }
            if new == .recording, old != .recording { return .start }
            if old == .recording, new != .recording { return .stop }
            return nil
        }
        .sensoryFeedback(trigger: model.status.hint, CaptureHint.feedback)
        .sensoryFeedback(trigger: model.status.trench.state) { old, new in
            new == .focused && old != .focused ? .success : nil
        }
        .onChange(of: model.status.trench.state) { _, state in
            if state == .focused || state == .unsure {
                AccessibilityNotification.Announcement(String(localized: state.title)).post()
            }
        }
        // A light tick every 100 000 points: the cloud growing, felt rather than watched.
        .sensoryFeedback(.impact(weight: .light), trigger: model.status.pointCount / 100_000)
        .onChange(of: model.status.hint) { _, hint in
            if hint.isWarning || hint == .full {
                AccessibilityNotification.Announcement(String(localized: hint.title)).post()
            }
        }
        .onChange(of: reduceMotion, initial: true) { _, reduces in model.setReducesMotion(reduces) }
        .onAppear { UIApplication.shared.isIdleTimerDisabled = true }
        .onDisappear {
            UIApplication.shared.isIdleTimerDisabled = false
            model.pause()
        }
    }

    private func upload() {
        Task {
            guard let url = await model.export() else { return }
            let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
            store.upload(
                file: url, name: trimmed.isEmpty ? Self.defaultName() : trimmed, isCapture: true)
            dismiss()
        }
    }

    private func retry() {
        if case .failed(.export) = model.phase { model.returnToReview() } else { model.restart() }
    }

    private func openSettings() {
        if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
    }

    /// "Trench 12 Nov 2026 at 03:40": tells captures apart in the list.
    static func defaultName(_ date: Date = .now) -> String {
        String(localized: "Trench \(date.formatted(date: .abbreviated, time: .shortened))")
    }
}

/// The AR camera feed with the coverage overlay.
private struct ARViewContainer: UIViewRepresentable {
    let model: CaptureModel

    func makeUIView(context: Context) -> ARView {
        let view = ARView(frame: .zero, cameraMode: .ar, automaticallyConfigureSession: false)
        view.renderOptions = [
            .disableMotionBlur, .disableDepthOfField, .disablePersonOcclusion, .disableGroundingShadows,
            .disableAREnvironmentLighting,
        ]
        model.attach(view)
        return view
    }

    func updateUIView(_ view: ARView, context: Context) {}
}

/// Everything drawn over the camera image, in the Camera app's grammar: close and the recording
/// time at the top, guidance under them, the reticle in the middle, and the shutter with what
/// the capture holds at the bottom. While recording, only what recording needs stays.
struct CaptureHUD: View {
    let phase: CaptureModel.Phase
    let status: CaptureStatus
    var onClose: () -> Void
    var onShutter: () -> Void
    var onStartOver: () -> Void
    var onSettings: () -> Void
    var onRetry: () -> Void
    var onDismiss: () -> Void
    var onAcceptTrench: () -> Void
    var onKeepEverything: () -> Void
    var onDetectTrench: () -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var chrome: CaptureChrome { CaptureChrome(phase: phase, pointCount: status.pointCount) }

    /// Controls that come and go: they grow out of their place rather than slide in.
    private var pop: AnyTransition {
        reduceMotion ? .opacity : .scale(scale: 0.8).combined(with: .opacity)
    }

    var body: some View {
        ZStack {
            if phase == .ready || phase == .recording {
                // Centred on the whole screen, as the camera image is.
                Reticle(hint: status.hint, distance: status.distance)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .ignoresSafeArea()
                    .transition(.opacity)
            }

            VStack(spacing: Space.m) {
                topBar
                if case .failed(let failure) = phase {
                    FailureCard(failure: failure, onSettings: onSettings, onRetry: onRetry, onClose: onDismiss)
                        .riseTransition()
                } else {
                    HintPill(hint: status.hint)
                }
                if phase == .ready || phase == .recording {
                    TrenchFocusChip(
                        trench: status.trench, onAccept: onAcceptTrench, onKeepEverything: onKeepEverything,
                        onDetect: onDetectTrench
                    )
                    .transition(pop)
                }
                Spacer()
                bottomControls
            }
            .padding(.horizontal, Space.l)
            .padding(.bottom, Space.s)
        }
        .motion(Motion.smooth, value: phase)
        .motion(Motion.snappy, value: status.hint)
        .motion(Motion.snappy, value: status.trench.state)
        .motion(Motion.snappy, value: chrome)
    }

    private var topBar: some View {
        ZStack {
            if chrome.showsTimer {
                RecordingTimer(seconds: status.recordedSeconds)
                    .transition(pop)
            }
            HStack {
                if chrome.showsClose {
                    Button(action: onClose) {
                        Image(systemName: "xmark")
                            .font(.body.weight(.semibold))
                            .frame(width: 44, height: 44)
                    }
                    .buttonStyle(.glass)
                    .buttonBorderShape(.circle)
                    .accessibilityLabel("Close")
                    .transition(pop)
                }
                Spacer()
            }
        }
        .frame(minHeight: 44)
    }

    private var bottomControls: some View {
        VStack(spacing: Space.l) {
            if chrome.showsReadouts {
                CaptureReadouts(status: status)
                    .transition(pop)
            }
            // The shutter stays centred, whatever comes and goes beside it.
            ShutterButton(isRecording: phase == .recording, fill: status.fill, action: onShutter)
                .disabled(phase != .ready && phase != .recording)
                .frame(maxWidth: .infinity)
                .overlay(alignment: .leading) {
                    if chrome.showsStartOver {
                        Button(action: onStartOver) {
                            Image(systemName: "arrow.counterclockwise")
                                .font(.title3.weight(.semibold))
                                .frame(width: 52, height: 52)
                        }
                        .buttonStyle(.glass)
                        .buttonBorderShape(.circle)
                        .accessibilityLabel("Start over")
                        .transition(pop)
                    }
                }
        }
    }
}

/// Which controls the capture screen shows. As in the Camera app, recording steps everything
/// back but the shutter, the time and a way to start over.
/// Equal when the same controls show, so a growing point count doesn't count as a change.
struct CaptureChrome: Equatable {
    let showsClose: Bool
    let showsTimer: Bool
    let showsStartOver: Bool
    let showsReadouts: Bool

    init(phase: CaptureModel.Phase, pointCount: Int) {
        let isRecording = phase == .recording
        showsClose = !isRecording
        showsTimer = isRecording
        showsStartOver = isRecording && pointCount > 0
        showsReadouts = isRecording && pointCount > 0
    }
}

// MARK: - Controls

/// Record and stop, in the shape people know from the Camera app. While recording, the ring
/// around it fills with the room the capture has used.
struct ShutterButton: View {
    var isRecording: Bool
    var fill: Double
    var action: () -> Void

    /// Share of the ring drawn bright: all of it before recording, then the room used.
    nonisolated static func ringProgress(fill: Double, isRecording: Bool) -> Double {
        guard isRecording else { return 1 }
        guard fill.isFinite else { return 0 }
        return min(max(fill, 0), 1)
    }

    var body: some View {
        Button(action: action) {
            ZStack {
                Circle()
                    .stroke(.white.opacity(0.3), lineWidth: 4)
                Circle()
                    .trim(from: 0, to: Self.ringProgress(fill: fill, isRecording: isRecording))
                    .stroke(.white, style: StrokeStyle(lineWidth: 4, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                    // Recording starts a fresh ring rather than unwinding the full one.
                    .id(isRecording)
                    .transition(.opacity)
                // Scaled rather than resized, so it shrinks about its centre; the corner is
                // 8 pt once scaled down to 30 pt.
                RoundedRectangle(cornerRadius: isRecording ? 8 * 62 / 30 : 31, style: .continuous)
                    .fill(.red)
                    .frame(width: 62, height: 62)
                    .scaleEffect(isRecording ? 30 / 62 : 1)
            }
            .padding(2)
            .frame(width: 78, height: 78)
            .shadow(color: .black.opacity(0.25), radius: 8, y: 2)
            .contentShape(.circle)
        }
        .buttonStyle(PressableCardStyle())
        .motion(Motion.snappy, value: isRecording)
        .motion(Motion.smooth, value: fill)
        .accessibilityLabel(isRecording ? "Stop recording" : "Start recording")
        .accessibilityValue(
            isRecording ? Text("Capture \(min(max(fill, 0), 1).formatted(.percent.precision(.fractionLength(0)))) full") : Text(""))
    }
}

private struct HintPill: View {
    let hint: CaptureHint
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        // One pill that reshapes around the new words rather than a new pill each time: the
        // words blur from one to the next inside it, and nothing spills past its edge.
        Label {
            Text(hint.title)
        } icon: {
            Image(systemName: hint.symbol)
                .foregroundStyle(hint.isWarning ? Ink.orange : Color.primary)
        }
        .id(hint)
        .transition(reduceMotion ? AnyTransition.opacity : AnyTransition(.blurReplace))
        .font(.subheadline.weight(.semibold))
        .multilineTextAlignment(.leading)
        .padding(.horizontal, Space.l)
        .padding(.vertical, Space.m)
        .clipShape(.capsule)
        .glassEffect(.regular, in: .capsule)
        .accessibilityAddTraits(.updatesFrequently)
    }
}

/// What the capture knows about the trench, and the person's say in it: confirm a doubtful
/// find, or keep everything whatever the detector thinks.
struct TrenchFocusChip: View {
    let trench: TrenchStatus
    var onAccept: () -> Void
    var onKeepEverything: () -> Void
    var onDetect: () -> Void

    private var detail: Text {
        switch trench.state {
        case .searching: Text("Everything is kept until it’s found")
        case .unsure: Text("Confirm it, or keep everything")
        case .off: Text("Everything in view is kept")
        case .focused:
            if let width = trench.width, let depth = trench.depth {
                Text("\(Fmt.metres(Double(width))) m wide, \(Fmt.metres(Double(depth))) m deep")
            } else {
                Text(verbatim: "")
            }
        }
    }

    var body: some View {
        HStack(spacing: Space.m) {
            Image(systemName: trench.state.symbol)
                .font(.body.weight(.semibold))
                .foregroundStyle(trench.state == .focused ? Color.cyan : Color.primary)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 1) {
                Text(trench.state.title).font(.footnote.weight(.semibold))
                detail.font(.caption2).foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .accessibilityElement(children: .combine)
            .accessibilityAddTraits(.updatesFrequently)
            actions
                .font(.footnote.weight(.semibold))
                .buttonStyle(.glass)
                .controlSize(.small)
                .fixedSize()
        }
        .lineLimit(2)
        .padding(.leading, Space.l)
        .padding(.trailing, Space.s)
        .padding(.vertical, Space.s)
        .frame(minHeight: 52)
        .glassEffect(.regular, in: .capsule)
        .dynamicTypeSize(...DynamicTypeSize.xxLarge)
    }

    @ViewBuilder private var actions: some View {
        switch trench.state {
        case .searching:
            EmptyView()
        case .unsure:
            Button("Yes", action: onAccept)
                .accessibilityLabel("Use this trench")
            Button("Keep All", action: onKeepEverything)
        case .focused:
            Button("Keep All", action: onKeepEverything)
        case .off:
            Button("Detect", action: onDetect)
        }
    }
}

/// The trench's outline over the camera image, dashed until it is confirmed.
private struct TrenchOutlineLayer: View {
    let model: CaptureModel

    var body: some View {
        let runs = model.trenchOutline
        let isFocused = model.status.trench.state == .focused
        Canvas { context, _ in
            var path = Path()
            for run in runs { path.addLines(run) }
            context.stroke(
                path, with: .color(isFocused ? .cyan : .white),
                style: StrokeStyle(lineWidth: 2.5, lineCap: .round, lineJoin: .round, dash: isFocused ? [] : [8, 7]))
        }
        .shadow(color: .black.opacity(0.4), radius: 2)
        .ignoresSafeArea()
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

// MARK: - HUD

/// Corner brackets at the centre of the view, where the distance is measured. They close in as
/// the capture gets going and turn orange when the surface is too near or too far.
private struct Reticle: View {
    let hint: CaptureHint
    let distance: Float?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// While searching, the brackets breathe: the capture is looking for a surface.
    @State private var breathes = false

    private enum Mode { case searching, outOfRange, ready, scanning }

    private var mode: Mode {
        switch hint {
        case .moveCloser, .moveBack: .outOfRange
        case .ready, .full: .ready
        case .scanning: .scanning
        case .startTracking, .relocalize, .slowDown, .lowDetail: .searching
        }
    }

    private var side: CGFloat {
        switch mode {
        case .searching: 92
        case .outOfRange: 80
        case .ready: 68
        case .scanning: 60
        }
    }

    /// Always over the camera image, so fixed colours rather than light/dark ones.
    private var tint: Color { mode == .outOfRange ? .orange : .white }

    var body: some View {
        ZStack {
            CornerBrackets()
                .stroke(tint, style: StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round))
                .frame(width: side, height: side)
                .scaleEffect(breathes ? 1.08 : 1)
                .opacity(mode == .searching ? (breathes ? 0.35 : 0.6) : 1)
            Circle()
                .fill(tint)
                .frame(width: 4, height: 4)
                .opacity(mode == .searching ? 0 : 1)
            if let distance, mode != .searching {
                Text(Fmt.metresText(Double(distance)))
                    .font(.system(.caption, design: .rounded, weight: .semibold))
                    .monospacedDigit()
                    .foregroundStyle(tint)
                    .contentTransition(.numericText(value: Double(distance)))
                    .fixedSize()
                    .offset(y: side / 2 + 16)
            }
        }
        .shadow(color: .black.opacity(0.4), radius: 3)
        // Sized with the brackets around it; VoiceOver reads the distance in full.
        .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
        .motion(Motion.snappy, value: mode)
        .motion(Motion.fade, value: distance)
        .onChange(of: mode == .searching && !reduceMotion, initial: true) { _, searching in
            withAnimation(searching ? Motion.pulse : Motion.resolved(Motion.snappy, reduceMotion: reduceMotion)) {
                breathes = searching
            }
        }
        .allowsHitTesting(false)
        .accessibilityElement()
        .accessibilityLabel("Distance to surface")
        .accessibilityValue(distance.map { Fmt.metresSpoken(Double($0)) } ?? "")
        .accessibilityAddTraits(.updatesFrequently)
        .accessibilityHidden(distance == nil || mode == .searching)
    }
}

private nonisolated struct CornerBrackets: Shape {
    func path(in rect: CGRect) -> Path {
        let arm = min(rect.width, rect.height) * 0.22
        var path = Path()
        for (corner, dx, dy) in [
            (CGPoint(x: rect.minX, y: rect.minY), 1.0, 1.0), (CGPoint(x: rect.maxX, y: rect.minY), -1.0, 1.0),
            (CGPoint(x: rect.minX, y: rect.maxY), 1.0, -1.0), (CGPoint(x: rect.maxX, y: rect.maxY), -1.0, -1.0),
        ] {
            path.move(to: CGPoint(x: corner.x + dx * arm, y: corner.y))
            path.addLine(to: corner)
            path.addLine(to: CGPoint(x: corner.x, y: corner.y + dy * arm))
        }
        return path
    }
}

/// Marks where recording started, pinned to that spot in the world as the phone moves.
private struct StartMarkerLayer: View {
    let model: CaptureModel

    var body: some View {
        ZStack(alignment: .topLeading) {
            Color.clear
            if let point = model.startMarker {
                StartMarker()
                    .position(point)
                    .transition(.opacity)
            }
        }
        .ignoresSafeArea()
        .animation(Motion.fade, value: model.startMarker == nil)
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

private struct StartMarker: View {
    var body: some View {
        ZStack {
            Circle()
                .strokeBorder(.white, lineWidth: 2)
                .frame(width: 14, height: 14)
            Circle()
                .fill(.cyan)
                .frame(width: 5, height: 5)
            Text("Start")
                .font(.caption2.weight(.bold))
                .textCase(.uppercase)
                .tracking(0.6)
                .foregroundStyle(.white)
                .padding(.horizontal, Space.s)
                .padding(.vertical, 3)
                .background(.black.opacity(0.5), in: .capsule)
                .fixedSize()
                .offset(y: -22)
        }
        .shadow(color: .black.opacity(0.3), radius: 2)
    }
}

/// What the capture holds so far, compact over the camera like the Camera app's zoom control:
/// the length along the trench and the points recorded. The room left is the shutter's ring.
/// Figures in the result's style at HUD size, so the numbers read the same before and after.
private struct CaptureReadouts: View {
    let status: CaptureStatus
    private static let figure = Font.system(.subheadline, design: .rounded, weight: .semibold).monospacedDigit()
    private static let unit = Font.caption.weight(.semibold)

    var body: some View {
        HStack(spacing: Space.m) {
            Label {
                MetricValue(value: Fmt.metres(Double(status.length)), unit: "m", font: Self.figure, unitFont: Self.unit)
            } icon: {
                Image(systemName: "ruler")
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Length")
            .accessibilityValue(Fmt.metresSpoken(Double(status.length)))

            Text("\(Text(status.pointCount.formatted(.number.notation(.compactName))).font(Self.figure).foregroundStyle(.primary)) points")
                .font(Self.unit)
                .foregroundStyle(.secondary)
                .contentTransition(.numericText())
        }
        .font(.subheadline.weight(.semibold))
        .monospacedDigit()
        // The numeric transition only plays inside an animation.
        .motion(Motion.snappy, value: status.pointCount)
        .lineLimit(1)
        .padding(.horizontal, Space.l)
        .padding(.vertical, Space.s + 2)
        .glassEffect(.regular, in: .capsule)
        // A HUD over the camera: one line at any size; a long press shows it enlarged.
        .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
        .accessibilityElement(children: .combine)
        .accessibilityShowsLargeContentViewer()
    }
}

/// The recording time at the top of the screen, white on red as in the Camera app.
struct RecordingTimer: View {
    let seconds: Int

    nonisolated static func text(seconds: Int) -> String {
        Duration.seconds(seconds).formatted(.time(pattern: .minuteSecond(padMinuteToLength: 2)))
    }

    var body: some View {
        Text(Self.text(seconds: seconds))
            .font(.body.weight(.semibold))
            .monospacedDigit()
            .foregroundStyle(.white)
            .contentTransition(.numericText())
            .motion(Motion.snappy, value: seconds)
            .padding(.horizontal, Space.s + 2)
            .padding(.vertical, Space.xs)
            .background(.red, in: .rect(cornerRadius: 6, style: .continuous))
            .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
            .accessibilityElement()
            .accessibilityLabel("Recording time")
            .accessibilityValue(Duration.seconds(seconds).formatted(.units(allowed: [.minutes, .seconds], width: .wide)))
            .accessibilityAddTraits(.updatesFrequently)
    }
}

private struct FailureCard: View {
    let failure: CaptureModel.Failure
    var onSettings: () -> Void
    var onRetry: () -> Void
    var onClose: () -> Void

    var body: some View {
        VStack(spacing: Space.m) {
            Image(systemName: failure == .cameraDenied ? "camera.fill" : "exclamationmark.triangle.fill")
                .font(.title)
                .foregroundStyle(failure == .cameraDenied ? Color.secondary : Ink.orange)
            Text(title).font(.headline)
            Text(message)
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
            HStack {
                Button("Close", action: onClose).buttonStyle(.glass)
                if failure == .cameraDenied {
                    Button("Open Settings", action: onSettings).buttonStyle(.glassProminent)
                } else {
                    Button("Try Again", action: onRetry).buttonStyle(.glassProminent)
                }
            }
            .controlSize(.large)
        }
        .padding(Space.xl)
        .glassEffect(.regular, in: .rect(cornerRadius: Radius.card))
        .accessibilityElement(children: .contain)
    }

    private var title: LocalizedStringKey {
        switch failure {
        case .cameraDenied: "Camera access is off"
        case .session: "Capture stopped"
        case .export: "Couldn’t save the capture"
        }
    }

    private var message: String {
        switch failure {
        case .cameraDenied:
            String(localized: "Allow TrenchTwin to use the camera in Settings to capture trenches.")
        case .session(let message), .export(let message): message
        }
    }
}

// MARK: - Review

private struct CaptureReviewSheet: View {
    @Binding var name: String
    @Binding var keepsOnlyTrench: Bool
    let pointCount: Int
    /// A trench is held, so the capture can be limited to it.
    let canFocus: Bool
    let isExporting: Bool
    let plyFile: PLYFile
    var onUpload: () -> Void
    var onKeepScanning: () -> Void
    var onDiscard: () -> Void
    @State private var confirmDiscard = false

    var body: some View {
        NavigationStack {
            Form {
                Section("Name") {
                    TextField("Name", text: $name)
                        .submitLabel(.done)
                }
                if canFocus {
                    Section {
                        Toggle("Keep only the trench", isOn: $keepsOnlyTrench)
                    } footer: {
                        Text(
                            "Keeps the trench and \(Fmt.metres(Double(TrenchDetector.groundMargin))) m of ground around it, which the analysis needs. Turn this off to send everything recorded."
                        )
                    }
                }
                Section {
                    LabeledContent("Points", value: pointCount.formatted(.number))
                } footer: {
                    Text("The cloud goes to the TrenchTwin server on your network, which measures the trench and looks for pipes.")
                }
                Section {
                    ShareLink(item: plyFile, preview: SharePreview(Text(verbatim: "\(plyFile.name).ply"))) {
                        Label("Export PLY", systemImage: "square.and.arrow.up")
                    }
                    .disabled(pointCount == 0)
                } footer: {
                    Text("The raw points, for CloudCompare or other point-cloud software.")
                }
                Section {
                    Button("Discard Capture", role: .destructive) { confirmDiscard = true }
                }
            }
            .navigationTitle("New Trench")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Keep Scanning", action: onKeepScanning)
                }
                ToolbarItem(placement: .confirmationAction) {
                    if isExporting {
                        ProgressView()
                    } else {
                        Button("Analyse", action: onUpload)
                            .disabled(pointCount == 0)
                    }
                }
            }
            .disabled(isExporting)
            .confirmationDialog("Discard this capture?", isPresented: $confirmDiscard, titleVisibility: .visible) {
                Button("Discard Capture", role: .destructive, action: onDiscard)
            } message: {
                Text("The points recorded so far will be lost.")
            }
        }
        .presentationDetents([.medium, .large])
        .interactiveDismissDisabled()
    }
}

// MARK: - No LiDAR

private struct CaptureUnavailableView: View {
    var onImport: (URL) -> Void
    var onDemo: () -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var showImporter = false

    var body: some View {
        NavigationStack {
            ContentUnavailableView {
                Label("No LiDAR Scanner", systemImage: "camera.metering.unknown")
            } description: {
                Text(
                    "Capturing a trench needs an iPhone Pro or iPad Pro with a LiDAR Scanner. You can still analyse a point cloud from another scanner, or try the demo trench."
                )
            } actions: {
                Button("Import Point Cloud", systemImage: "square.and.arrow.down") { showImporter = true }
                    .buttonStyle(.glassProminent)
                Button("Analyse Demo Trench", systemImage: "wand.and.stars") {
                    onDemo()
                    dismiss()
                }
                .buttonStyle(.glass)
            }
            .controlSize(.large)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Close", systemImage: "xmark") { dismiss() }
                }
            }
            .fileImporter(isPresented: $showImporter, allowedContentTypes: ScansView.importTypes) { result in
                if case .success(let url) = result {
                    onImport(url)
                    dismiss()
                }
            }
        }
    }
}

// MARK: - Hint wording

extension TrenchFocus.State {
    var title: LocalizedStringResource {
        switch self {
        case .searching: "Looking for the trench"
        case .unsure: "Is this the trench?"
        case .focused: "Trench in focus"
        case .off: "Trench detection off"
        }
    }

    var symbol: String {
        switch self {
        case .searching: "scope"
        case .unsure: "questionmark.circle"
        case .focused: "checkmark.circle.fill"
        case .off: "square.dashed"
        }
    }
}

extension CaptureHint {
    var title: LocalizedStringResource {
        switch self {
        case .startTracking: "Move slowly to start tracking"
        case .relocalize: "Point back at where you were scanning"
        case .slowDown: "Slow down"
        case .lowDetail: "Too little detail here. Aim at the trench"
        case .moveCloser: "Get within 3\u{00A0}m of the trench"
        case .moveBack: "Move back a little"
        case .ready: "Aim at the trench, then record"
        case .scanning: "Walk slowly along the trench, sweeping walls and floor"
        case .full: "Capture is full. Stop to save it"
        }
    }

    /// What the hand feels as guidance changes: the person is often looking at the trench, not
    /// at the screen.
    static func feedback(from old: CaptureHint, to new: CaptureHint) -> SensoryFeedback? {
        if new == .full { return .success }
        if new.isWarning { return .warning }
        // Back on target after a warning: a soft tick, like a level settling.
        if old.isWarning, new == .ready || new == .scanning { return .impact(flexibility: .soft, intensity: 0.6) }
        return nil
    }

    var symbol: String {
        switch self {
        case .startTracking: "move.3d"
        case .relocalize: "arrow.uturn.backward"
        case .slowDown: "tortoise"
        case .lowDetail: "eye.slash"
        case .moveCloser: "figure.walk"
        case .moveBack: "arrow.backward"
        case .ready: "viewfinder"
        case .scanning: "figure.walk.motion"
        case .full: "checkmark.circle"
        }
    }
}
