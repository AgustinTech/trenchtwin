import Foundation
import simd

/// A measured point with its camera colour.
public struct ColoredPoint: Sendable, Equatable {
    public var position: SIMD3<Float>
    public var color: SIMD3<UInt8>

    public init(position: SIMD3<Float>, color: SIMD3<UInt8>) {
        self.position = position
        self.color = color
    }
}

/// Merges LiDAR frames into one cloud with at most one point per voxel. Each voxel keeps
/// the running mean of what fell into it, so sweeping a surface twice refines it instead of
/// doubling it, and the cloud's size follows the scanned area rather than the scan time.
public struct VoxelAccumulator: Sendable {
    public let voxelSize: Float
    /// Voxels kept at most; later points only refine existing voxels.
    public let capacity: Int

    private var slots: [Int64: Int32] = [:]
    public private(set) var positions: [SIMD3<Float>] = []
    private var colorMeans: [SIMD3<Float>] = []
    /// Depth samples each point has averaged, up to `maxHits`. A point seen once may be noise;
    /// one seen again and again, as the phone moves, is solid.
    public private(set) var observations: [UInt16] = []
    private let inverseSize: Float

    /// Observations a voxel averages before it starts to follow new ones (an exponential mean).
    static let maxHits: UInt16 = 32

    public init(voxelSize: Float = 0.01, capacity: Int = 1_000_000) {
        self.voxelSize = voxelSize
        self.capacity = capacity
        inverseSize = 1 / voxelSize
    }

    public var count: Int { positions.count }
    public var isFull: Bool { count >= capacity }

    /// Per-voxel colour, rounded.
    public var colors: [SIMD3<UInt8>] {
        colorMeans.map { SIMD3<UInt8>($0.rounded(.toNearestOrEven)) }
    }

    /// Adds points and returns how many new voxels they filled.
    @discardableResult
    public mutating func insert(_ points: [ColoredPoint]) -> Int {
        var touched: [Int32] = []
        return insert(points, touched: &touched)
    }

    /// Adds points like `insert(_:)`, appending to `touched` the index of every point each one
    /// created or refined, so a view of the cloud can follow it without copying all of it.
    @discardableResult
    public mutating func insert(_ points: [ColoredPoint], touched: inout [Int32]) -> Int {
        var added = 0
        touched.reserveCapacity(touched.count + points.count)
        for point in points {
            let key = Self.key(point.position * inverseSize)
            if let slot = slots[key] {
                let i = Int(slot)
                if observations[i] < Self.maxHits { observations[i] += 1 }
                let weight = 1 / Float(observations[i])
                positions[i] += (point.position - positions[i]) * weight
                colorMeans[i] += (SIMD3<Float>(point.color) - colorMeans[i]) * weight
                touched.append(slot)
            } else if positions.count < capacity {
                let slot = Int32(positions.count)
                slots[key] = slot
                positions.append(point.position)
                colorMeans.append(SIMD3<Float>(point.color))
                observations.append(1)
                touched.append(slot)
                added += 1
            }
        }
        return added
    }

    public mutating func removeAll() {
        slots.removeAll(keepingCapacity: true)
        positions.removeAll(keepingCapacity: true)
        colorMeans.removeAll(keepingCapacity: true)
        observations.removeAll(keepingCapacity: true)
    }

    /// The cloud as binary PLY in TrenchTwin's frame (metres, z up), limited to `region` if given.
    public func ply(keeping region: TrenchRegion? = nil) throws -> Data {
        guard let region else {
            return try PLYWriter.encode(points: positions.map(zUp(fromYUp:)), colors: colors)
        }
        let kept = positions.indices.filter { region.contains(positions[$0]) }
        let all = colors
        return try PLYWriter.encode(points: kept.map { zUp(fromYUp: positions[$0]) }, colors: kept.map { all[$0] })
    }

    /// Points over `region`.
    public func count(in region: TrenchRegion) -> Int {
        positions.reduce(0) { $0 + (region.contains($1) ? 1 : 0) }
    }

    /// Packs a voxel index into 21 bits per axis: unique within ±10 km at 1 cm voxels.
    static func key(_ scaled: SIMD3<Float>) -> Int64 {
        let i = SIMD3<Int64>(scaled.rounded(.down))
        let mask: Int64 = (1 << 21) - 1
        return (i.x & mask) | (i.y & mask) << 21 | (i.z & mask) << 42
    }
}
