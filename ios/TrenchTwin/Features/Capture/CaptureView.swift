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

            StartMarkerLayer(model: model)

            if model.phase == .ready || model.phase == .recording {
                // Centred on the whole screen, as the camera image is.
                Reticle(hint: model.status.hint, distance: model.status.distance)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .ignoresSafeArea()
                    .transition(.opacity)
            }

            VStack(spacing: Space.m) {
                topBar
                if case .failed(let failure) = model.phase {
                    FailureCard(failure: failure, onSettings: openSettings, onRetry: retry, onClose: { dismiss() })
                        .riseTransition()
                } else {
                    HintPill(hint: model.status.hint)
                }
                Spacer()
                if model.phase == .recording || model.status.pointCount > 0 {
                    TelemetryPanel(status: model.status, isRecording: model.phase == .recording)
                        .riseTransition()
                }
                bottomBar
            }
            .padding(.horizontal, Space.l)
            .padding(.bottom, Space.s)
            .motion(Motion.smooth, value: model.phase)
            .motion(Motion.snappy, value: model.status.hint)
        }
        // Over the camera, like the Camera app: dark glass and light text whatever the appearance.
        .environment(\.colorScheme, .dark)
        .persistentSystemOverlays(.hidden)
        .sheet(isPresented: isReviewing) {
            CaptureReviewSheet(
                name: $name, pointCount: model.status.pointCount, isExporting: model.phase == .exporting,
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

    private var topBar: some View {
        HStack {
            Button {
                if model.status.pointCount > 0 { confirmClose = true } else { dismiss() }
            } label: {
                Image(systemName: "xmark")
                    .font(.body.weight(.semibold))
                    .frame(width: 44, height: 44)
            }
            .buttonStyle(.glass)
            .buttonBorderShape(.circle)
            .accessibilityLabel("Close")

            Spacer()
        }
    }

    private var bottomBar: some View {
        HStack {
            Group {
                if model.phase == .recording, model.status.pointCount > 0 {
                    Button {
                        confirmDiscard = true
                    } label: {
                        Image(systemName: "arrow.counterclockwise")
                            .font(.title3.weight(.semibold))
                            .frame(width: 52, height: 52)
                    }
                    .buttonStyle(.glass)
                    .buttonBorderShape(.circle)
                    .accessibilityLabel("Start over")
                    .transition(.opacity)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            ShutterButton(isRecording: model.phase == .recording) {
                if model.phase == .recording { model.stopRecording() } else { model.startRecording() }
            }
            .disabled(model.phase != .ready && model.phase != .recording)

            Color.clear.frame(maxWidth: .infinity, maxHeight: 1)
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

// MARK: - Controls

/// Record and stop, in the shape people know from the Camera app.
private struct ShutterButton: View {
    var isRecording: Bool
    var action: () -> Void

    var body: some View {
        Button(action: action) {
            ZStack {
                Circle()
                    .strokeBorder(.white, lineWidth: 4)
                    .frame(width: 78, height: 78)
                RoundedRectangle(cornerRadius: isRecording ? 8 : 31, style: .continuous)
                    .fill(.red)
                    .frame(width: isRecording ? 30 : 62, height: isRecording ? 30 : 62)
            }
            .shadow(color: .black.opacity(0.25), radius: 8, y: 2)
            .contentShape(.circle)
        }
        .buttonStyle(PressableCardStyle())
        .motion(Motion.snappy, value: isRecording)
        .accessibilityLabel(isRecording ? "Stop recording" : "Start recording")
    }
}

private struct HintPill: View {
    let hint: CaptureHint
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        Label {
            Text(hint.title)
        } icon: {
            Image(systemName: hint.symbol)
                .foregroundStyle(hint.isWarning ? Ink.orange : Color.primary)
        }
        .font(.subheadline.weight(.semibold))
        .multilineTextAlignment(.leading)
        .padding(.horizontal, Space.l)
        .padding(.vertical, Space.m)
        .glassEffect(.regular, in: .capsule)
        .id(hint)
        .transition(reduceMotion ? AnyTransition.opacity : AnyTransition(.blurReplace))
        .accessibilityAddTraits(.updatesFrequently)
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
                    .font(.caption.weight(.semibold))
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

/// What the capture holds so far: recording time, length along the trench, points, and how
/// much room is left.
private struct TelemetryPanel: View {
    let status: CaptureStatus
    let isRecording: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: Space.m) {
            HStack(alignment: .top, spacing: Space.l) {
                Readout(title: "Time", value: Duration.seconds(status.recordedSeconds).formatted(.time(pattern: .minuteSecond))) {
                    RecordingDot(isActive: isRecording)
                }
                Readout(title: "Length", value: Fmt.metresText(Double(status.length)))
                Readout(title: "Points", value: status.pointCount.formatted(.number.notation(.compactName)))
            }
            CapacityBar(fill: status.fill)
        }
        .padding(Space.l)
        .glassEffect(.regular, in: .rect(cornerRadius: Radius.card))
        // A HUD over the camera: it stays one row, so it never covers the view; at accessibility
        // sizes a long press shows each reading enlarged.
        .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
    }
}

private struct Readout<Badge: View>: View {
    let title: LocalizedStringResource
    let value: String
    @ViewBuilder var badge: Badge

    init(title: LocalizedStringResource, value: String, @ViewBuilder badge: () -> Badge = { EmptyView() }) {
        self.title = title
        self.value = value
        self.badge = badge()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: Space.xs) {
                badge
                Text(title)
                    .font(.caption2.weight(.semibold))
                    .textCase(.uppercase)
                    .tracking(0.6)
                    .foregroundStyle(.secondary)
            }
            Text(value)
                .font(.title3.weight(.semibold))
                .monospacedDigit()
                .contentTransition(.numericText())
                // The numeric transition only plays inside an animation.
                .motion(Motion.snappy, value: value)
                .lineLimit(1)
                .minimumScaleFactor(0.8)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
        .accessibilityShowsLargeContentViewer { Text("\(Text(title)) \(value)") }
    }
}

private struct RecordingDot: View {
    let isActive: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var dimmed = false

    var body: some View {
        Circle()
            .fill(isActive ? Color.red : Color.secondary)
            .frame(width: 7, height: 7)
            .opacity(dimmed ? 0.35 : 1)
            .onChange(of: isActive && !reduceMotion, initial: true) { _, pulses in
                withAnimation(pulses ? Motion.pulse : Motion.fade) { dimmed = pulses }
            }
            .accessibilityHidden(true)
    }
}

/// How much of the cloud's capacity is used; at the end, the capture is full.
private struct CapacityBar: View {
    let fill: Double

    var body: some View {
        Capsule()
            .fill(.white.opacity(0.18))
            .frame(height: 3)
            .overlay(alignment: .leading) {
                GeometryReader { geo in
                    Capsule()
                        .fill(.cyan)
                        .frame(width: max(geo.size.width * min(fill, 1), fill > 0 ? 3 : 0))
                }
            }
            .motion(Motion.smooth, value: fill)
            .accessibilityElement()
            .accessibilityLabel("Capacity used")
            .accessibilityValue(Text(min(fill, 1), format: .percent.precision(.fractionLength(0))))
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
    let pointCount: Int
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
