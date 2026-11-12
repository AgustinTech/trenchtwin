import SwiftUI

/// Where the analysis runs: the TrenchTwin API on a Mac in the same network.
struct ServerSettingsView: View {
    @Environment(ScanStore.self) private var store
    @Environment(\.dismiss) private var dismiss
    @State private var draft = ""

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("192.168.1.20:8000", text: $draft)
                        .keyboardType(.URL)
                        .textContentType(.URL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .submitLabel(.done)
                        .onSubmit(apply)
                        .accessibilityLabel("Server address")
                    status
                } header: {
                    Text("Server address")
                } footer: {
                    Text("Scans are analysed by the TrenchTwin server. Your iPhone and the Mac must be on the same Wi‑Fi.")
                }

                Section("Start the server on your Mac") {
                    Text(verbatim: "trenchtwin serve --host 0.0.0.0")
                        .font(.callout.monospaced())
                        .textSelection(.enabled)
                    Text("Then enter the Mac’s address, shown in System Settings › Wi‑Fi › Details. Use this only on a network you trust: the server has no login.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            .navigationTitle("Server")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") {
                        apply()
                        dismiss()
                    }
                }
            }
            .onAppear { draft = store.serverURLString }
            .task { await store.checkConnection() }
        }
    }

    private func apply() {
        guard draft != store.serverURLString else { return }
        store.serverURLString = draft
        Task {
            await store.checkConnection()
            await store.refresh()
        }
    }

    @ViewBuilder private var status: some View {
        HStack {
            switch store.connection {
            case .unknown:
                Label("Not checked", systemImage: "circle.dashed").foregroundStyle(.secondary)
            case .checking:
                Label {
                    Text("Checking…")
                } icon: {
                    ProgressView()
                }
                .foregroundStyle(.secondary)
            case .online(let version):
                Label("Connected · TrenchTwin \(version)", systemImage: "checkmark.circle.fill")
                    .foregroundStyle(Ink.green)
            case .offline(let message):
                Label(message, systemImage: "wifi.exclamationmark").foregroundStyle(Ink.orange)
            }
            Spacer()
            Button("Check") { apply(); Task { await store.checkConnection() } }
                .buttonStyle(.borderless)
        }
        .font(.subheadline)
    }
}
