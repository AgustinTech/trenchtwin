import simd

/// The plan cells a focused capture keeps: the trench's opening and the ground around it.
public struct TrenchRegion: Sendable, Equatable {
    public static let cellSize: Float = 0.1

    private var cells: Set<Int64> = []

    public init() {}

    public var isEmpty: Bool { cells.isEmpty }

    /// Whether a point in ARKit's frame (y up) lies over the region.
    public func contains(_ point: SIMD3<Float>) -> Bool {
        // Written so that NaN fails too.
        guard abs(point.x) < 1e6, abs(point.z) < 1e6 else { return false }
        return cells.contains(
            Self.key(column: Self.index(point.x), row: Self.index(point.z)))
    }

    public mutating func formUnion(_ other: TrenchRegion) {
        cells.formUnion(other.cells)
    }

    mutating func insert(column: Int, row: Int) {
        cells.insert(Self.key(column: column, row: row))
    }

    static func index(_ value: Float) -> Int {
        Int((value / cellSize).rounded(.down))
    }

    private static func key(column: Int, row: Int) -> Int64 {
        Int64(column) << 32 | Int64(UInt32(truncatingIfNeeded: row))
    }
}

/// A trench found in what the camera has seen.
public struct TrenchDetection: Sendable, Equatable {
    /// How sure the detector is, 0...1; see `TrenchDetector.confidence`.
    public var confidence: Float
    public var width: Float
    public var length: Float
    /// Below the ground beside it, in metres.
    public var depth: Float
    /// The opening at ground height, as a closed loop in ARKit's frame.
    public var outline: [SIMD3<Float>]
    /// The opening plus `TrenchDetector.groundMargin` of ground around it.
    public var region: TrenchRegion
}

/// Finds an open trench in a point cloud in ARKit's frame (y up, gravity-aligned).
///
/// A trench is what lies below the surface the person stands on. So the ground is the broad
/// level a handheld phone's height below the camera, and the trench is the largest area that
/// drops below it with ground on its banks. A room has nothing below its floor, whatever
/// furniture stands on it.
public enum TrenchDetector {
    /// Ground kept on every side of the opening, which the analysis fits the ground on. Cropped
    /// to 1 m around the trench, 40 OpenTrench3D captures kept their depth within 5 cm (at 0.5 m,
    /// 4 did not); the rest allows for the coarser opening found here.
    public static let groundMargin: Float = 1.5

    /// Where the ground can be below a handheld phone.
    static let groundBelowCamera: ClosedRange<Float> = 0.5...2.2
    /// Shallower dips are ruts or kerbs.
    static let minDepth: Float = 0.25
    static let minArea: Float = 0.4
    static let minLength: Float = 0.6
    static let widthRange: ClosedRange<Float> = 0.2...6
    /// A cell whose heights span more holds a wall or a face, not ground (as in `_ground.py`).
    static let faceSpread: Float = 0.15
    /// A level counts as the ground if it covers this share of the broadest level. The highest
    /// such level wins, since a scan aimed into a trench can see more floor than ground.
    static let groundShare: Float = 0.35
    static let groundBand: Float = 0.2
    static let maxSlope: Float = 0.3
    static let sliceLength: Float = 0.25
    /// Distances beyond the opening's edge where a bank is looked for.
    static let bankOffsets: [Float] = [0.15, 0.3, 0.45]
    /// Standing this far above the ground counts as rising from it.
    static let riseHeight: Float = 0.4
    /// Share of the seen cells that may rise from the ground (spoil, a kerb, a machine) before
    /// the candidate starts to lose confidence, and how much more rules it out.
    static let riseAllowed: Float = 0.1
    static let riseSpan: Float = 0.15
    /// Plan cells searched at most: 60 m × 60 m.
    static let maxCells = 360_000

    /// How sure a candidate is. One well-seen bank is the main evidence, since a phone at the
    /// rim often sees little of the bank under it. Much standing above the level taken as ground
    /// (the walls of a room) rules it out.
    static func confidence(nearBank: Float, farBank: Float, elongation: Float, rise: Float) -> Float {
        let evidence =
            0.35 * min(nearBank / 0.4, 1) + 0.45 * min(farBank / 0.6, 1) + 0.2 * min(elongation / 1.5, 1)
        return evidence * (1 - min(max((rise - riseAllowed) / riseSpan, 0), 1))
    }

    public static func detect(points: [SIMD3<Float>], cameraHeight: Float) -> TrenchDetection? {
        // Surfaces near the phone's height or above it can't be the ground or the trench.
        guard let grid = PlanGrid(points: points, ceiling: cameraHeight - groundBelowCamera.lowerBound / 2),
            let ground = GroundPlane(grid: grid, cameraHeight: cameraHeight),
            let opening = grid.largestDepression(below: ground),
            Float(opening.count) * TrenchRegion.cellSize * TrenchRegion.cellSize >= minArea,
            let shape = OpeningShape(cells: opening, grid: grid),
            shape.length >= minLength, widthRange.contains(shape.width)
        else { return nil }

        // Cells closed over a gap hold no heights.
        let depths = opening.map { ground.height(at: grid.centre(of: $0)) - grid.bottom[$0] }
            .filter { !$0.isNaN }.sorted()
        guard !depths.isEmpty else { return nil }
        let banks = shape.bankSupport(grid: grid, ground: ground)
        let rise = grid.riseShare(of: points, above: ground)
        let confidence = Self.confidence(
            nearBank: min(banks.0, banks.1), farBank: max(banks.0, banks.1),
            elongation: shape.length / shape.width, rise: rise)
        return TrenchDetection(
            confidence: confidence, width: shape.width, length: shape.length,
            depth: depths[depths.count / 2], outline: shape.outline(ground: ground),
            region: grid.region(around: opening))
    }
}

// MARK: - Plan grid

/// Upper and lower surface of the cloud in plan cells.
private struct PlanGrid {
    let firstColumn: Int
    let firstRow: Int
    let columns: Int
    let rows: Int
    /// 90th and 10th percentile of each cell's heights; NaN in an empty cell.
    var top: [Float]
    var bottom: [Float]

    init?(points: [SIMD3<Float>], ceiling: Float) {
        var low = SIMD2(Int.max, Int.max)
        var high = SIMD2(Int.min, Int.min)
        let kept = points.filter { $0.y < ceiling && abs($0.x) < 1e6 && abs($0.z) < 1e6 }
        for p in kept {
            let c = SIMD2(TrenchRegion.index(p.x), TrenchRegion.index(p.z))
            low = pointwiseMin(low, c)
            high = pointwiseMax(high, c)
        }
        guard !kept.isEmpty else { return nil }
        firstColumn = low.x
        firstRow = low.y
        columns = high.x - low.x + 1
        rows = high.y - low.y + 1
        guard columns * rows <= TrenchDetector.maxCells else { return nil }

        var counts = [Int32](repeating: 0, count: columns * rows + 1)
        let ids = kept.map { p in
            (TrenchRegion.index(p.z) - low.y) * (high.x - low.x + 1) + TrenchRegion.index(p.x) - low.x
        }
        for id in ids { counts[id + 1] += 1 }
        for i in 1..<counts.count { counts[i] += counts[i - 1] }
        var next = counts
        var heights = [Float](repeating: 0, count: kept.count)
        for (id, p) in zip(ids, kept) {
            heights[Int(next[id])] = p.y
            next[id] += 1
        }
        top = [Float](repeating: .nan, count: columns * rows)
        bottom = top
        for i in 0..<(columns * rows) {
            let start = Int(counts[i])
            let end = Int(counts[i + 1])
            guard end - start >= 2 else { continue }
            heights[start..<end].sort()
            let skip = (end - start - 1) / 10
            top[i] = heights[end - 1 - skip]
            bottom[i] = heights[start + skip]
        }
    }

    func centre(of cell: Int) -> SIMD2<Float> {
        SIMD2(Float(firstColumn + cell % columns) + 0.5, Float(firstRow + cell / columns) + 0.5)
            * TrenchRegion.cellSize
    }

    func cell(at plan: SIMD2<Float>) -> Int? {
        let column = TrenchRegion.index(plan.x) - firstColumn
        let row = TrenchRegion.index(plan.y) - firstRow
        guard (0..<columns).contains(column), (0..<rows).contains(row) else { return nil }
        return row * columns + column
    }

    func isFlat(_ cell: Int) -> Bool {
        top[cell] - bottom[cell] <= TrenchDetector.faceSpread
    }

    /// Share of the seen cells with something standing above the ground, the phone's height
    /// and beyond included: the walls and ceiling of a room reach past it.
    func riseShare(of points: [SIMD3<Float>], above ground: GroundPlane) -> Float {
        var risen = [Bool](repeating: false, count: top.count)
        for p in points where abs(p.x) < 1e6 && abs(p.z) < 1e6 {
            let plan = SIMD2(p.x, p.z)
            if p.y > ground.height(at: plan) + TrenchDetector.riseHeight, let cell = cell(at: plan) {
                risen[cell] = true
            }
        }
        var seen = 0
        var standing = 0
        for i in top.indices where risen[i] || !top[i].isNaN {
            seen += 1
            if risen[i] { standing += 1 }
        }
        return seen == 0 ? 0 : Float(standing) / Float(seen)
    }

    /// The largest connected area below the ground, with gaps of one cell closed.
    func largestDepression(below ground: GroundPlane) -> [Int]? {
        var mask = [Bool](repeating: false, count: top.count)
        for i in mask.indices where bottom[i] < ground.height(at: centre(of: i)) - TrenchDetector.minDepth {
            mask[i] = true
        }
        mask = morphed(morphed(mask, grow: true), grow: false)

        var seen = [Bool](repeating: false, count: mask.count)
        var best: [Int] = []
        for start in mask.indices where mask[start] && !seen[start] {
            var component: [Int] = []
            var stack = [start]
            seen[start] = true
            while let cell = stack.popLast() {
                component.append(cell)
                forEachNeighbour(of: cell) { n in
                    if mask[n], !seen[n] {
                        seen[n] = true
                        stack.append(n)
                    }
                }
            }
            if component.count > best.count { best = component }
        }
        return best.isEmpty ? nil : best
    }

    private func morphed(_ mask: [Bool], grow: Bool) -> [Bool] {
        var out = mask
        for i in mask.indices where mask[i] != grow {
            forEachNeighbour(of: i) { n in
                if mask[n] == grow { out[i] = grow }
            }
        }
        return out
    }

    private func forEachNeighbour(of cell: Int, _ body: (Int) -> Void) {
        let column = cell % columns
        let row = cell / columns
        for r in max(row - 1, 0)...min(row + 1, rows - 1) {
            for c in max(column - 1, 0)...min(column + 1, columns - 1) where r != row || c != column {
                body(r * columns + c)
            }
        }
    }

    /// The cells within the ground margin of the opening, past the edge of the grid too: the
    /// capture needs them as soon as the camera reaches them.
    func region(around opening: [Int]) -> TrenchRegion {
        let reach = Int((TrenchDetector.groundMargin / TrenchRegion.cellSize).rounded(.up))
        let width = columns + 2 * reach
        let height = rows + 2 * reach
        var stamped = [Bool](repeating: false, count: width * height)
        let disk = (-reach...reach).flatMap { r in
            (-reach...reach).compactMap { c in c * c + r * r <= reach * reach ? SIMD2(c, r) : nil }
        }
        let inside = Set(opening)
        for cell in opening {
            var isEdge = false
            forEachNeighbour(of: cell) { if !inside.contains($0) { isEdge = true } }
            let column = cell % columns + reach
            let row = cell / columns + reach
            if isEdge || cell % columns == 0 || cell % columns == columns - 1 || cell / columns == 0
                || cell / columns == rows - 1
            {
                for d in disk { stamped[(row + d.y) * width + column + d.x] = true }
            } else {
                stamped[row * width + column] = true
            }
        }
        var region = TrenchRegion()
        for i in stamped.indices where stamped[i] {
            region.insert(column: firstColumn + i % width - reach, row: firstRow + i / width - reach)
        }
        return region
    }
}

// MARK: - Ground

/// The ground near the camera: `y = height + slope · (plan - centre)`.
private struct GroundPlane {
    let centre: SIMD2<Float>
    var slope = SIMD2<Float>.zero
    var level: Float

    func height(at plan: SIMD2<Float>) -> Float {
        level + simd_dot(slope, plan - centre)
    }

    init?(grid: PlanGrid, cameraHeight: Float) {
        let range = TrenchDetector.groundBelowCamera
        let lowest = cameraHeight - range.upperBound
        let binSize: Float = 0.05
        let binCount = Int((range.upperBound - range.lowerBound) / binSize) + 1
        var bins = [Int](repeating: 0, count: binCount)
        var flat: [(plan: SIMD2<Float>, top: Float)] = []
        for i in grid.top.indices where grid.isFlat(i) {
            let top = grid.top[i]
            guard top >= lowest, top <= cameraHeight - range.lowerBound else { continue }
            bins[min(Int((top - lowest) / binSize), binCount - 1)] += 1
            flat.append((grid.centre(of: i), top))
        }
        let smooth = bins.indices.map { i in
            bins[max(i - 1, 0)...min(i + 1, binCount - 1)].reduce(0, +)
        }
        guard let peak = smooth.max(), peak >= 30,
            let bin = smooth.lastIndex(where: { Float($0) >= TrenchDetector.groundShare * Float(peak) })
        else { return nil }

        level = lowest + (Float(bin) + 0.5) * binSize
        centre = flat.reduce(.zero) { $0 + $1.plan } / Float(flat.count)
        for _ in 0..<3 {
            let near = flat.filter { abs($0.top - height(at: $0.plan)) < TrenchDetector.groundBand }
            guard near.count >= 3, let fit = Self.fit(near, centre: centre) else { break }
            guard simd_length(fit.slope) <= TrenchDetector.maxSlope else { break }
            slope = fit.slope
            level = fit.level
        }
    }

    private static func fit(_ cells: [(plan: SIMD2<Float>, top: Float)], centre: SIMD2<Float>)
        -> (slope: SIMD2<Float>, level: Float)?
    {
        var normal = simd_float3x3()
        var right = SIMD3<Float>.zero
        for cell in cells {
            let d = cell.plan - centre
            let row = SIMD3(d.x, d.y, 1)
            normal.columns.0 += row * row.x
            normal.columns.1 += row * row.y
            normal.columns.2 += row * row.z
            right += row * cell.top
        }
        guard abs(normal.determinant) > 1e-3 else { return nil }
        let x = normal.inverse * right
        return (SIMD2(x.x, x.y), x.z)
    }
}

// MARK: - Shape of the opening

/// The opening along its main direction, cut into short slices.
private struct OpeningShape {
    let origin: SIMD2<Float>
    let axis: SIMD2<Float>
    let across: SIMD2<Float>
    /// Position along the axis and the edges across it, per slice that holds cells.
    let slices: [(along: Float, low: Float, high: Float)]
    let length: Float
    let width: Float

    init?(cells: [Int], grid: PlanGrid) {
        let plan = cells.map(grid.centre(of:))
        let mean = plan.reduce(.zero, +) / Float(plan.count)
        var xx: Float = 0
        var zz: Float = 0
        var xz: Float = 0
        for p in plan {
            let d = p - mean
            xx += d.x * d.x
            zz += d.y * d.y
            xz += d.x * d.y
        }
        let angle = 0.5 * atan2(2 * xz, xx - zz)
        let axis = SIMD2(cos(angle), sin(angle))
        let across = SIMD2(-axis.y, axis.x)
        let along = plan.map { simd_dot($0 - mean, axis) }
        let sorted = along.sorted()
        let cut = (sorted.count - 1) / 100
        let start = sorted[cut]
        let length = sorted[sorted.count - 1 - cut] - start + TrenchRegion.cellSize
        let count = max(Int((length / TrenchDetector.sliceLength).rounded(.up)), 1)
        var low = [Float](repeating: .infinity, count: count)
        var high = [Float](repeating: -.infinity, count: count)
        let halfCell = TrenchRegion.cellSize / 2
        for (p, a) in zip(plan, along) {
            let slice = min(max(Int((a - start) / TrenchDetector.sliceLength), 0), count - 1)
            let v = simd_dot(p - mean, across)
            low[slice] = min(low[slice], v - halfCell)
            high[slice] = max(high[slice], v + halfCell)
        }
        let slices = (0..<count).compactMap { i -> (along: Float, low: Float, high: Float)? in
            guard low[i].isFinite else { return nil }
            return (start + (Float(i) + 0.5) * TrenchDetector.sliceLength, low[i], high[i])
        }
        guard !slices.isEmpty else { return nil }
        let widths = slices.map { $0.high - $0.low }.sorted()
        origin = mean
        self.axis = axis
        self.across = across
        self.slices = slices
        self.length = length
        width = widths[widths.count / 2]
    }

    private func plan(along: Float, across v: Float) -> SIMD2<Float> {
        origin + axis * along + across * v
    }

    /// Share of the slices with level ground just beyond each edge.
    func bankSupport(grid: PlanGrid, ground: GroundPlane) -> (Float, Float) {
        func isBank(along: Float, edge: Float, side: Float) -> Bool {
            TrenchDetector.bankOffsets.contains { offset in
                let p = plan(along: along, across: edge + side * offset)
                guard let cell = grid.cell(at: p), grid.isFlat(cell) else { return false }
                return abs(grid.top[cell] - ground.height(at: p)) < TrenchDetector.groundBand
            }
        }
        let n = Float(slices.count)
        let left = slices.filter { isBank(along: $0.along, edge: $0.low, side: -1) }.count
        let right = slices.filter { isBank(along: $0.along, edge: $0.high, side: 1) }.count
        return (Float(left) / n, Float(right) / n)
    }

    /// Both edges, smoothed over neighbouring slices, joined into a loop on the ground.
    func outline(ground: GroundPlane) -> [SIMD3<Float>] {
        func smoothed(_ values: [Float]) -> [Float] {
            values.indices.map { i in
                let window = values[max(i - 1, 0)...min(i + 1, values.count - 1)]
                return window.reduce(0, +) / Float(window.count)
            }
        }
        let low = smoothed(slices.map(\.low))
        let high = smoothed(slices.map(\.high))
        let first = slices.indices.map { plan(along: slices[$0].along, across: low[$0]) }
        let second = slices.indices.reversed().map { plan(along: slices[$0].along, across: high[$0]) }
        return (first + second).map { SIMD3($0.x, ground.height(at: $0), $0.y) }
    }
}

// MARK: - Focus

/// What the capture does with detections: it records everything until a trench has held for
/// a moment, then keeps to it. When the trench is lost it records everything again, because
/// a missed stretch of trench costs more than a few extra points.
public struct TrenchFocus: Sendable, Equatable {
    public enum State: Sendable, Equatable {
        /// Nothing found yet.
        case searching
        /// Something that may be a trench; the person can accept it.
        case unsure
        /// A trench is held and the capture keeps to it.
        case focused
        /// The person chose to record everything.
        case off
    }

    public static let focusConfidence: Float = 0.7
    public static let unsureConfidence: Float = 0.35
    /// Detections in a row before the capture keeps to the trench.
    static let holdCount = 3
    /// Detections in a row without it before the capture records everything again.
    static let releaseCount = 6

    public private(set) var state: State = .searching
    public private(set) var detection: TrenchDetection?
    private var region = TrenchRegion()
    private var heldCount = 0
    private var missedCount = 0
    private var accepted = false

    public init() {}

    /// Where to keep points, or `nil` to keep them all.
    public var captureRegion: TrenchRegion? {
        state == .focused && !region.isEmpty ? region : nil
    }

    public mutating func update(_ new: TrenchDetection?) {
        guard state != .off else { return }
        let confidence = new?.confidence ?? 0
        if let new, confidence >= Self.unsureConfidence {
            detection = new
            missedCount = 0
        } else {
            missedCount += 1
        }
        heldCount = confidence >= Self.focusConfidence ? heldCount + 1 : 0

        if state == .focused {
            if let new, confidence >= Self.unsureConfidence { region.formUnion(new.region) }
            if missedCount >= Self.releaseCount {
                accepted = false
                state = .searching
                detection = nil
            }
        } else if heldCount >= Self.holdCount, let new {
            region.formUnion(new.region)
            state = .focused
        } else if accepted, let new, confidence >= Self.unsureConfidence {
            region.formUnion(new.region)
            state = .focused
        } else if confidence >= Self.unsureConfidence {
            state = .unsure
        } else if missedCount >= Self.releaseCount {
            state = .searching
            detection = nil
        }
    }

    /// The person confirms the candidate on screen.
    public mutating func acceptCandidate() {
        guard state == .unsure, let detection else { return }
        accepted = true
        region.formUnion(detection.region)
        missedCount = 0
        state = .focused
    }

    /// The person chooses to record everything from now on.
    public mutating func recordEverything() {
        state = .off
        detection = nil
        accepted = false
        heldCount = 0
        missedCount = 0
    }

    /// Back on after `recordEverything()`.
    public mutating func resume() {
        guard state == .off else { return }
        state = .searching
    }
}
