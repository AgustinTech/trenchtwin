import Foundation
import Observation
import TrenchTwinKit

/// A cloud on its way to the server: it has no scan id until the upload finishes.
@Observable
final class UploadJob: Identifiable {
    enum Phase: Equatable {
        case uploading(Double)
        case failed(String)
    }

    let id = UUID()
    let name: String
    let file: URL
    /// Written by this app's capture (`PLYWriter`: z up, metres), so the server need not guess.
    let isCapture: Bool
    var phase: Phase = .uploading(0)

    init(name: String, file: URL, isCapture: Bool = false) {
        self.name = name
        self.file = file
        self.isCapture = isCapture
    }
}

/// App-wide state: the server, the scan list, uploads and analyses in progress.
@Observable
final class ScanStore {
    enum Connection: Equatable {
        case unknown
        case checking
        case online(version: String)
        case offline(String)
    }

    static let defaultServer = "http://127.0.0.1:8000"
    private static let serverKey = "serverURL"

    var serverURLString: String {
        didSet {
            UserDefaults.standard.set(serverURLString, forKey: Self.serverKey)
            connection = .unknown
        }
    }

    private(set) var connection: Connection = .unknown
    private(set) var scans: [Scan] = []
    private(set) var uploads: [UploadJob] = []
    private(set) var hasLoaded = false
    /// Bumped when an analysis finishes, so views can play feedback.
    private(set) var finishedCount = 0
    /// Bumped when an upload or an analysis fails.
    private(set) var failedCount = 0
    var lastError: String?

    private var watchers: [String: Task<Void, Never>] = [:]

    init(serverURL: String? = nil) {
        serverURLString =
            serverURL ?? UserDefaults.standard.string(forKey: Self.serverKey) ?? Self.defaultServer
    }

    /// Nil while the address cannot be parsed as http(s)://host[:port].
    var client: APIClient? {
        guard let url = Self.parseServerURL(serverURLString) else { return nil }
        return APIClient(baseURL: url)
    }

    /// Accepts "192.168.1.20:8000" as well as full URLs; only http and https.
    static func parseServerURL(_ text: String) -> URL? {
        var trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.contains("://") { trimmed = "http://" + trimmed }
        guard let url = URL(string: trimmed), let scheme = url.scheme?.lowercased(),
            scheme == "http" || scheme == "https", let host = url.host(), !host.isEmpty
        else { return nil }
        return url
    }

    /// `trenchtwin://scan/<id>` -> id, when the id is valid.
    static func scanID(fromDeepLink url: URL) -> String? {
        guard url.scheme == "trenchtwin", url.host() == "scan" else { return nil }
        let id = url.lastPathComponent
        return APIClient.isValidScanID(id) ? id : nil
    }

    func checkConnection() async {
        guard let client else {
            connection = .offline(String(localized: "Enter a server address such as 192.168.1.20:8000."))
            return
        }
        connection = .checking
        do {
            let health = try await client.health()
            connection = .online(version: health.version)
        } catch {
            connection = .offline(Self.describe(error))
        }
    }

    func refresh() async {
        guard let client else {
            await checkConnection()
            hasLoaded = true
            return
        }
        do {
            let list = try await client.scans()
            scans = list
            if case .online = connection {} else { await checkConnection() }
            for scan in list where !scan.isFinished { watch(scan.id) }
            lastError = nil
        } catch {
            connection = .offline(Self.describe(error))
        }
        hasLoaded = true
    }

    /// Analyses one of the server's synthetic scenes; handy without a LiDAR iPhone.
    func startDemo() async {
        guard let client else { return }
        do {
            let scan = try await client.startDemo(name: String(localized: "Demo trench"))
            insert(scan)
            watch(scan.id)
        } catch {
            lastError = Self.describe(error)
        }
    }

    /// Uploads a cloud and then follows its analysis. Returns the job for progress display.
    @discardableResult
    func upload(file: URL, name: String, isCapture: Bool = false) -> UploadJob {
        let job = UploadJob(name: name, file: file, isCapture: isCapture)
        uploads.insert(job, at: 0)
        Task { await run(job) }
        return job
    }

    func retry(_ job: UploadJob) {
        job.phase = .uploading(0)
        Task { await run(job) }
    }

    func dismiss(_ job: UploadJob) {
        uploads.removeAll { $0.id == job.id }
    }

    private func run(_ job: UploadJob) async {
        guard let client else {
            job.phase = .failed(String(localized: "Set the server address first."))
            failedCount += 1
            return
        }
        do {
            let scan = try await client.upload(
                file: job.file, name: job.name,
                upAxis: job.isCapture ? PLYWriter.upAxis : nil,
                units: job.isCapture ? PLYWriter.units : nil
            ) { fraction in
                Task { @MainActor in
                    if case .uploading(let old) = job.phase, fraction > old { job.phase = .uploading(fraction) }
                }
            }
            uploads.removeAll { $0.id == job.id }
            insert(scan)
            watch(scan.id)
        } catch {
            job.phase = .failed(Self.describe(error))
            failedCount += 1
        }
    }

    func delete(_ scan: Scan) async {
        guard let client else { return }
        do {
            try await client.delete(scanID: scan.id)
            scans.removeAll { $0.id == scan.id }
        } catch {
            lastError = Self.describe(error)
        }
    }

    func scan(id: String) -> Scan? { scans.first { $0.id == id } }

    private func insert(_ scan: Scan) {
        if let i = scans.firstIndex(where: { $0.id == scan.id }) {
            scans[i] = scan
        } else {
            scans.insert(scan, at: 0)
        }
    }

    /// Follows a scan until its analysis finishes, updating the list in place.
    private func watch(_ id: String) {
        guard watchers[id] == nil, let client else { return }
        watchers[id] = Task { [weak self] in
            do {
                for try await update in client.updates(scanID: id) {
                    guard let self else { return }
                    self.receive(update)
                }
            } catch {
                self?.lastError = Self.describe(error)
            }
            self?.watchers[id] = nil
        }
    }

    /// A new state of a scan being followed.
    func receive(_ update: Scan) {
        var summary = update
        summary.analysis = nil  // the list keeps summaries only
        insert(summary)
        switch update.status {
        case .done: finishedCount += 1
        case .failed: failedCount += 1
        case .queued, .processing: break
        }
    }

    /// One sentence for the UI; never a raw error dump.
    static func describe(_ error: any Error) -> String {
        if let api = error as? APIError { return api.message }
        if let client = error as? ClientError { return client.localizedDescription }
        if let url = error as? URLError {
            switch url.code {
            case .cannotConnectToHost, .cannotFindHost, .timedOut, .networkConnectionLost:
                return String(localized: "Can’t reach the server. Check that it is running and on the same Wi‑Fi.")
            case .notConnectedToInternet:
                return String(localized: "This iPhone is offline. Connect it to the same Wi‑Fi as the Mac.")
            default:
                return url.localizedDescription
            }
        }
        if error is DecodingError {
            return String(localized: "The server sent data this app doesn’t understand. Update the app or the server.")
        }
        return error.localizedDescription
    }
}
