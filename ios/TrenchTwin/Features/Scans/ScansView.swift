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
                    if store.hasLoaded && store.scans.isEmpty && store.uploads.isEmpty {
                        EmptyScansView(
                            isOnline: store.client != nil && store.connection != .checking,
                            onImport: { showImporter = true },
                            onDemo: { Task { await store.startDemo() } })
                    }
                }
                .padding(.horizontal, Space.l)
                .padding(.bottom, 96)
                .motion(Motion.smooth, value: store.scans.map(\.id))
                .motion(Motion.smooth, value: store.uploads.map(\.id))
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
        .sheet(isPresented: $showSettings) { ServerSettingsView() }
        .fullScreenCover(isPresented: $showCapture) {
            CaptureView(onImport: importCloud, onDemo: { Task { await store.startDemo() } })
        }
        .fileImporter(isPresented: $showImporter, allowedContentTypes: Self.importTypes) { result in
            if case .success(let url) = result { importCloud(url) }
        }
        .confirmationDialog(
            "Delete this scan?", isPresented: .init(get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } }),
            titleVisibility: .visible, presenting: pendingDelete
        ) { scan in
            Button("Delete “\(scan.name)”", role: .destructive) { Task { await store.delete(scan) } }
        } message: { _ in
            Text("The scan and its results are removed from the server.")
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

/// The primary action, floating above the list in Liquid Glass.
struct CaptureButton: View {
    var action: () -> Void

    var body: some View {
        Button(action: action) {
            Label("Scan Trench", systemImage: "viewfinder")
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
        case .online: .green
        case .offline: .orange
        }
    }
}

/// An inline, dismissible error. Errors never block the list.
struct ErrorBanner: View {
    let message: String
    var onDismiss: () -> Void

    var body: some View {
        HStack(alignment: .top, spacing: Space.m) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
            Text(message).font(.subheadline).frame(maxWidth: .infinity, alignment: .leading)
            Button {
                onDismiss()
            } label: {
                Image(systemName: "xmark").font(.footnote.weight(.semibold))
            }
            .buttonStyle(.borderless)
            .accessibilityLabel("Dismiss")
        }
        .card(padding: Space.m)
    }
}

/// First run: what the app does and three ways to start.
struct EmptyScansView: View {
    var isOnline: Bool
    var onImport: () -> Void
    var onDemo: () -> Void

    var body: some View {
        VStack(spacing: Space.xl) {
            TrenchGlyph(spec: .placeholder, pipes: 2, isAnalysing: true)
                .frame(width: 180, height: 130)
                .padding(.top, Space.xxl)
            VStack(spacing: Space.s) {
                Text("Scan your first trench")
                    .font(.title2.weight(.bold))
                Text("Walk along the trench with your iPhone. TrenchTwin measures depth, width and pipes, and checks the result against your QA rules.")
                    .font(.body)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
            }
            VStack(spacing: Space.m) {
                Button("Analyse Demo Trench", systemImage: "wand.and.stars", action: onDemo)
                    .buttonStyle(.glass)
                    .disabled(!isOnline)
                Button("Import Point Cloud", systemImage: "square.and.arrow.down", action: onImport)
                    .buttonStyle(.borderless)
            }
            .controlSize(.large)
        }
        .padding(.horizontal, Space.l)
        .frame(maxWidth: .infinity)
    }
}
