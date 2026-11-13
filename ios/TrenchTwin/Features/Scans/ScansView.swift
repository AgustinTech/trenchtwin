import SwiftUI
import TrenchTwinKit
import UniformTypeIdentifiers

/// Home: every trench scanned, newest first, with the capture button always in reach.
struct ScansView: View {
    @Environment(ScanStore.self) private var store
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var zoom
    @State private var path: [String] = []
    @State private var showSettings = false
    @State private var showImporter = false
    @State private var showCapture = false
    @State private var pendingDelete: Scan?

    /// Formats `trenchtwin.io` reads.
    static let importTypes: [UTType] = ["ply", "las", "laz", "xyz", "txt", "csv", "pts", "obj"]
        .compactMap { UTType(filenameExtension: $0) }

    var body: some View {
        NavigationStack(path: $path) {
            ScrollView {
                LazyVStack(spacing: Space.m) {
                    if let error = store.lastError {
                        ErrorBanner(message: error) { store.lastError = nil }
                            .riseTransition()
                    }
                    ForEach(store.uploads) { job in
                        UploadRow(job: job, onRetry: { store.retry(job) }, onDismiss: { store.dismiss(job) })
                            .riseTransition()
                    }
                    ForEach(store.scans) { scan in
                        NavigationLink(value: scan.id) {
                            ScanRow(scan: scan)
                        }
                        .buttonStyle(PressableCardStyle())
                        .matchedTransitionSource(id: scan.id, in: zoom)
                        .contextMenu {
                            Button("Delete", systemImage: "trash", role: .destructive) { pendingDelete = scan }
                        }
                        .riseTransition()
                    }
                    if !store.hasLoaded {
                        LoadingScansView()
                    } else if store.scans.isEmpty && store.uploads.isEmpty {
                        // Offline, the list is unknown: "scan your first trench" would be wrong.
                        if case .offline(let message) = store.connection {
                            OfflineScansView(
                                message: message, onRetry: { await store.refresh() },
                                onSettings: { showSettings = true })
                        } else {
                            EmptyScansView(
                                isOnline: store.client != nil && store.connection != .checking,
                                onImport: { showImporter = true },
                                onDemo: { Task { await store.startDemo() } })
                        }
                    }
                }
                .padding(.horizontal, Space.l)
                .padding(.bottom, 96)
                .motion(Motion.smooth, value: store.scans.map(\.id))
                .motion(Motion.smooth, value: store.uploads.map(\.id))
                // A row changing state (analysing, done, failed) resizes in step with its neighbours.
                .motion(Motion.smooth, value: store.scans.map(\.status))
            }
            .background(Color(.systemGroupedBackground))
            .navigationTitle("Trenches")
            .refreshable { await store.refresh() }
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    ConnectionButton(connection: store.connection) { showSettings = true }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Menu {
                        Button("Import Point Cloud", systemImage: "square.and.arrow.down") { showImporter = true }
                        Button("Analyse Demo Trench", systemImage: "wand.and.stars") {
                            Task { await store.startDemo() }
                        }
                    } label: {
                        Label("Add", systemImage: "plus")
                    }
                }
            }
            .safeAreaInset(edge: .bottom) {
                CaptureButton { showCapture = true }
                    .padding(.bottom, Space.s)
            }
            .navigationDestination(for: String.self) { id in
                ResultView(scanID: id)
                    .navigationTransition(.zoom(sourceID: id, in: zoom))
            }
        }
        .task { await store.refresh() }
        .onOpenURL { url in
            if let id = ScanStore.scanID(fromDeepLink: url) { path = [id] }
        }
        .sensoryFeedback(.success, trigger: store.finishedCount)
        .sensoryFeedback(.error, trigger: store.failedCount)
        .sheet(isPresented: $showSettings) { ServerSettingsView() }
        .fullScreenCover(isPresented: $showCapture) {
            CaptureView(onImport: importCloud, onDemo: { Task { await store.startDemo() } })
        }
        .fileImporter(isPresented: $showImporter, allowedContentTypes: Self.importTypes) { result in
            if case .success(let url) = result { importCloud(url) }
        }
        .confirmationDialog(
            "Delete this trench?", isPresented: .init(get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } }),
            titleVisibility: .visible, presenting: pendingDelete
        ) { scan in
            Button("Delete “\(scan.name)”", role: .destructive) { Task { await store.delete(scan) } }
        } message: { _ in
            Text("Its measurements and exports are removed from the server. This can’t be undone.")
        }
    }

    /// Copies the picked file out of its security scope, then uploads it.
    private func importCloud(_ url: URL) {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let copy = folder.appending(path: url.lastPathComponent)
            try FileManager.default.copyItem(at: url, to: copy)
            store.upload(file: copy, name: url.deletingPathExtension().lastPathComponent)
        } catch {
            store.lastError = ScanStore.describe(error)
        }
    }
}

/// Scales down slightly while pressed, springing back on release.
struct PressableCardStyle: ButtonStyle {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed && !reduceMotion ? 0.97 : 1)
            .opacity(configuration.isPressed && reduceMotion ? 0.7 : 1)
            .animation(Motion.snappy, value: configuration.isPressed)
    }
}

/// SF Symbols that mean the same thing wherever they appear.
enum AppSymbol {
    /// Capturing a trench: the Scan Trench button and the first-run screen.
    static let scan = "viewfinder"
    /// An analysis running: points joined into a mesh.
    static let analysing = "point.3.filled.connected.trianglepath.dotted"
    /// A finished analysis: the trench's 3D model.
    static let model = "cube.transparent"
    /// An analysis that could not finish.
    static let failed = "exclamationmark.triangle"
}

/// The primary action, floating above the list in Liquid Glass.
struct CaptureButton: View {
    var action: () -> Void

    var body: some View {
        Button(action: action) {
            Label("Scan Trench", systemImage: AppSymbol.scan)
                .font(.headline)
                .padding(.horizontal, Space.l)
                .padding(.vertical, Space.s)
        }
        .buttonStyle(.glassProminent)
        .controlSize(.large)
        .accessibilityHint("Opens the camera to capture a trench with LiDAR.")
    }
}

/// Status dot for the server; tapping it opens the server settings.
struct ConnectionButton: View {
    let connection: ScanStore.Connection
    var action: () -> Void

    var body: some View {
        Button(action: action) {
            Label {
                Text(title)
            } icon: {
                Image(systemName: symbol)
                    .symbolRenderingMode(.palette)
                    .foregroundStyle(.white, tint)
                    .symbolEffect(.pulse, isActive: connection == .checking)
            }
        }
        .tint(tint)
        .accessibilityLabel(Text("Server: \(title)"))
        .accessibilityHint("Opens the server settings.")
    }

    private var title: String {
        switch connection {
        case .unknown, .checking: String(localized: "Connecting")
        case .online: String(localized: "Connected")
        case .offline: String(localized: "Offline")
        }
    }

    private var symbol: String {
        switch connection {
        case .unknown, .checking: "antenna.radiowaves.left.and.right"
        case .online: "checkmark.icloud.fill"
        case .offline: "icloud.slash.fill"
        }
    }

    private var tint: Color {
        switch connection {
        case .unknown, .checking: .secondary
        case .online: Ink.green
        case .offline: Ink.orange
        }
    }
}

/// An inline, dismissible error. Errors never block the list.
struct ErrorBanner: View {
    let message: String
    var onDismiss: () -> Void

    var body: some View {
        HStack(alignment: .top, spacing: Space.m) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Ink.orange)
            Text(message).font(.subheadline).frame(maxWidth: .infinity, alignment: .leading)
            Button {
                onDismiss()
            } label: {
                Image(systemName: "xmark").font(.footnote.weight(.semibold))
                    // A 13 pt glyph; the tap target is the 44 pt the HIG asks for.
                    .frame(width: 44, height: 44)
                    .contentShape(.rect)
            }
            .buttonStyle(.borderless)
            .padding(-Space.m)
            .accessibilityLabel("Dismiss")
        }
        .card(padding: Space.m)
    }
}

/// Stand-in rows while the first list loads, so the screen is never blank. They have the real
/// rows' shape, and their content breathes so the screen reads as loading rather than frozen;
/// under Reduce Motion it holds still.
struct LoadingScansView: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var dims = false

    var body: some View {
        VStack(spacing: Space.m) {
            ForEach(0..<3, id: \.self) { _ in
                HStack(spacing: Space.l) {
                    RoundedRectangle(cornerRadius: Radius.inner, style: .continuous)
                        .fill(Color(.tertiarySystemFill))
                        .frame(width: ScanRow.tileSide, height: ScanRow.tileSide)
                    VStack(alignment: .leading, spacing: Space.xs) {
                        HStack(alignment: .firstTextBaseline, spacing: Space.s) {
                            Text(verbatim: "Trench name").font(.headline)
                            Spacer(minLength: Space.s)
                            Text(verbatim: "2 min ago").font(.footnote)
                        }
                        Text(verbatim: "Depth 1.2 m  Width 0.6 m").font(.subheadline)
                    }
                }
                // The cards stay put; only what stands in for their content breathes.
                .opacity(dims ? 0.45 : 1)
                .card(padding: Space.m)
            }
        }
        .redacted(reason: .placeholder)
        .onChange(of: reduceMotion, initial: true) { _, reduces in
            withAnimation(reduces ? Motion.fade : Motion.pulse) { dims = !reduces }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Loading trenches")
    }
}

/// The server didn't answer, so the list is unknown: say so and offer the two ways out.
struct OfflineScansView: View {
    let message: String
    var onRetry: () async -> Void
    var onSettings: () -> Void
    @State private var isRetrying = false

    var body: some View {
        ContentUnavailableView {
            Label("Server Unavailable", systemImage: "icloud.slash")
        } description: {
            Text(message)
        } actions: {
            Button {
                Task {
                    isRetrying = true
                    await onRetry()
                    isRetrying = false
                }
            } label: {
                // The hidden title keeps the button's size, so nothing below it jumps.
                Text("Try Again")
                    .opacity(isRetrying ? 0 : 1)
                    .overlay { if isRetrying { ProgressView() } }
            }
            .buttonStyle(.glass)
            .disabled(isRetrying)
            Button("Server Settings", action: onSettings)
                .buttonStyle(.borderless)
        }
        .controlSize(.large)
        .padding(.top, Space.xxl)
    }
}

/// First run: what the app does and three ways to start, in the system's empty-state layout
/// with the Scan Trench button's symbol.
struct EmptyScansView: View {
    var isOnline: Bool
    var onImport: () -> Void
    var onDemo: () -> Void

    var body: some View {
        ContentUnavailableView {
            Label("Scan your first trench", systemImage: AppSymbol.scan)
        } description: {
            Text("Walk along the trench with your iPhone. TrenchTwin measures depth, width and pipes, and checks the result against your QA rules.")
        } actions: {
            Button("Analyse Demo Trench", systemImage: "wand.and.stars", action: onDemo)
                .buttonStyle(.glass)
                .disabled(!isOnline)
            Button("Import Point Cloud", systemImage: "square.and.arrow.down", action: onImport)
                .buttonStyle(.borderless)
        }
        .controlSize(.large)
        .padding(.top, Space.xxl)
    }
}
