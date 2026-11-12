import Foundation

// Mirrors of the JSON the TrenchTwin API returns (docs/api.md). Field names follow the
// server's snake_case through explicit coding keys. Coordinates are metres, z up, in the
// analysis' LOCAL frame unless a name says otherwise.

/// Lifecycle of a scan on the server.
public enum ScanStatus: String, Codable, Sendable, Hashable {
    case queued, processing, done, failed
}

/// Outcome of a QA check, or the worst outcome of an analysis. Ordered from best to worst.
public enum QAStatus: String, Codable, Sendable, Hashable, Comparable, CaseIterable {
    case pass, warn, fail

    private var rank: Int {
        switch self {
        case .pass: 0
        case .warn: 1
        case .fail: 2
        }
    }

    public static func < (lhs: QAStatus, rhs: QAStatus) -> Bool { lhs.rank < rhs.rank }
}

public struct QACounts: Codable, Sendable, Hashable {
    public var pass: Int
    public var warn: Int
    public var fail: Int

    public init(pass: Int, warn: Int, fail: Int) {
        self.pass = pass
        self.warn = warn
        self.fail = fail
    }

    public var total: Int { pass + warn + fail }
}

/// Headline figures of a finished scan, repeated in every scan summary.
public struct ScanMetrics: Codable, Sendable, Hashable {
    public var lengthM: Double
    public var depthMeanM: Double
    /// Absent in scans analysed by older server versions.
    public var depthMaxM: Double?
    public var widthTopM: Double?
    public var widthBottomM: Double?
    public var volumeM3: Double
    public var utilities: Int
    /// True when footprint evidence prevented a pipe search; a zero count then means "not searched".
    public var pipeFittingSkipped: Bool?
    public var qaCounts: QACounts?

    enum CodingKeys: String, CodingKey {
        case lengthM = "length_m"
        case depthMeanM = "depth_mean_m"
        case depthMaxM = "depth_max_m"
        case widthTopM = "width_top_m"
        case widthBottomM = "width_bottom_m"
        case volumeM3 = "volume_m3"
        case utilities
        case pipeFittingSkipped = "pipe_fitting_skipped"
        case qaCounts = "qa_counts"
    }
}

/// A scan as listed by `GET /api/scans`; `GET /api/scans/{id}` adds `analysis` once done.
public struct Scan: Codable, Sendable, Hashable, Identifiable {
    public var id: String
    public var name: String
    public var filename: String?
    public var createdAt: Date
    public var status: ScanStatus
    public var error: String?
    public var nPoints: Int?
    public var crs: String?
    public var qaStatus: QAStatus?
    public var metrics: ScanMetrics?
    public var hasSurface: Bool?
    public var analysis: Analysis?

    enum CodingKeys: String, CodingKey {
        case id, name, filename, status, error, crs, metrics, analysis
        case createdAt = "created_at"
        case nPoints = "n_points"
        case qaStatus = "qa_status"
        case hasSurface = "has_surface"
    }

    public var isFinished: Bool { status == .done || status == .failed }
}

public struct Analysis: Codable, Sendable, Hashable {
    public var version: String
    public var frame: TrenchFrame
    public var geometry: TrenchGeometry
    public var utilities: [Utility]
    public var qa: [QACheck]
    public var status: QAStatus
    public var warnings: [String]

    public init(
        version: String, frame: TrenchFrame, geometry: TrenchGeometry, utilities: [Utility],
        qa: [QACheck], status: QAStatus, warnings: [String]
    ) {
        self.version = version
        self.frame = frame
        self.geometry = geometry
        self.utilities = utilities
        self.qa = qa
        self.status = status
        self.warnings = warnings
    }

    /// Why the server did not search for pipes.
    public enum PipeSearchSkipReason: Sendable, Hashable {
        /// A ceiling, lid or plate covers the opening: the scan shows no open trench.
        case openingCovered
        /// The footprint does not support a single straight trench.
        case irregularFootprint
        /// No failed geometry check says why.
        case unstated
    }

    /// Why pipes were not searched, or `nil` when they were. The server reports a skipped
    /// search as a `utilities.detected` check without a value, and the cause as a failed
    /// geometry check.
    public var pipeSearchSkipReason: PipeSearchSkipReason? {
        guard qa.contains(where: { $0.id == "utilities.detected" && $0.value == nil }) else {
            return nil
        }
        let failed = Set(qa.filter { $0.status == .fail }.map(\.id))
        if failed.contains("geometry.open_top") { return .openingCovered }
        if failed.contains("geometry.footprint") { return .irregularFootprint }
        return .unstated
    }
}

/// Orthonormal trench frame: `u` along the axis, `v` across it, `w` up.
public struct TrenchFrame: Codable, Sendable, Hashable {
    public var originLocal: [Double]
    public var u: [Double]
    public var v: [Double]
    public var w: [Double]

    enum CodingKeys: String, CodingKey {
        case originLocal = "origin_local"
        case u, v, w
    }

    public init(originLocal: [Double], u: [Double], v: [Double], w: [Double]) {
        self.originLocal = originLocal
        self.u = u
        self.v = v
        self.w = w
    }
}

public struct TrenchGeometry: Codable, Sendable, Hashable {
    public var length: Double
    public var widthTop: Double
    public var widthBottom: Double
    public var depthMean: Double
    public var depthMin: Double
    public var depthMax: Double
    public var volume: Double
    public var floorSlopePct: Double
    public var floorRoughness: Double
    public var wallAngleLeftDeg: Double
    public var wallAngleRightDeg: Double
    public var floorCoverage: Double
    /// Closed polygon of the trench top edge (first == last), local xyz.
    public var outlineLocal: [[Double]]
    public var profile: LongProfile
    public var sections: [CrossSection]

    enum CodingKeys: String, CodingKey {
        case length, volume, profile, sections
        case widthTop = "width_top"
        case widthBottom = "width_bottom"
        case depthMean = "depth_mean"
        case depthMin = "depth_min"
        case depthMax = "depth_max"
        case floorSlopePct = "floor_slope_pct"
        case floorRoughness = "floor_roughness"
        case wallAngleLeftDeg = "wall_angle_left_deg"
        case wallAngleRightDeg = "wall_angle_right_deg"
        case floorCoverage = "floor_coverage"
        case outlineLocal = "outline_local"
    }
}

/// Values sampled along the trench axis; all arrays have one entry per station.
public struct LongProfile: Codable, Sendable, Hashable {
    public var stations: [Double]
    public var groundZ: [Double]
    public var floorZ: [Double]
    public var depth: [Double]
    public var widthTop: [Double]
    public var widthBottom: [Double]
    /// Whether floor points supported each station before interpolation; absent in older scans.
    public var floorObserved: [Bool]?

    enum CodingKeys: String, CodingKey {
        case stations, depth
        case groundZ = "ground_z"
        case floorZ = "floor_z"
        case widthTop = "width_top"
        case widthBottom = "width_bottom"
        case floorObserved = "floor_observed"
    }
}

/// A slice across the trench. `points` are (offset across, z local) pairs.
public struct CrossSection: Codable, Sendable, Hashable {
    public var station: Double
    public var points: [[Double]]
    public var groundZ: Double
    public var floorZ: Double
    public var topWidth: Double
    public var bottomWidth: Double
    public var depth: Double

    enum CodingKeys: String, CodingKey {
        case station, points, depth
        case groundZ = "ground_z"
        case floorZ = "floor_z"
        case topWidth = "top_width"
        case bottomWidth = "bottom_width"
    }
}

/// A detected pipe, fitted as a cylinder.
public struct Utility: Codable, Sendable, Hashable, Identifiable {
    public var id: String
    public var kind: String
    public var axisPointLocal: [Double]
    public var direction: [Double]
    public var radius: Double
    public var diameterMm: Double
    public var cover: Double
    public var station: Double
    public var crossingAngleDeg: Double
    public var visibleLength: Double
    public var inliers: Int
    public var rmse: Double
    public var confidence: Double

    enum CodingKeys: String, CodingKey {
        case id, kind, direction, radius, cover, station, inliers, rmse, confidence
        case axisPointLocal = "axis_point_local"
        case diameterMm = "diameter_mm"
        case crossingAngleDeg = "crossing_angle_deg"
        case visibleLength = "visible_length"
    }
}

public struct QACheck: Codable, Sendable, Hashable, Identifiable {
    public var id: String
    public var title: String
    public var status: QAStatus
    public var value: Double?
    public var limit: String
    public var unit: String
    public var message: String

    public init(
        id: String, title: String, status: QAStatus, value: Double?, limit: String, unit: String,
        message: String
    ) {
        self.id = id
        self.title = title
        self.status = status
        self.value = value
        self.limit = limit
        self.unit = unit
        self.message = message
    }
}

/// `GET /api/scans/{id}/section`: the stored cross-section closest to a station.
public struct SectionSlice: Codable, Sendable, Hashable {
    public struct Pipe: Codable, Sendable, Hashable, Identifiable {
        public var id: String
        public var offset: Double
        public var z: Double
        public var radius: Double
    }

    public var station: Double
    public var points: [[Double]]
    public var groundZ: Double
    public var floorZ: Double
    public var topWidth: Double
    public var bottomWidth: Double
    public var depth: Double
    public var utilities: [Pipe]

    enum CodingKeys: String, CodingKey {
        case station, points, depth, utilities
        case groundZ = "ground_z"
        case floorZ = "floor_z"
        case topWidth = "top_width"
        case bottomWidth = "bottom_width"
    }
}

/// Downloads offered by `GET /api/scans/{id}/exports/{name}`.
public enum ExportKind: String, CaseIterable, Sendable, Identifiable {
    case report = "report.html"
    case dxf = "drawing.dxf"
    case geojson = "trench.geojson"
    case classifiedLAZ = "classified.laz"
    case classifiedPLY = "classified.ply"
    case sections = "sections.csv"
    case profile = "profile.csv"
    case utilities = "utilities.csv"
    case analysis = "analysis.json"

    public var id: String { rawValue }
}
