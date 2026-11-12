import Testing

@testable import TrenchTwin

struct AxisTicksTests {
    /// A short trench keeps readable labels: 0.70 m reads 0.0, 0.2, 0.4, 0.6 m along the
    /// profile, not "0 m 0 m 0 m 1 m".
    @Test func aShortTrenchKeepsItsDecimals() {
        let ticks = AxisTicks.along(length: 0.70)
        #expect(ticks.digits == 1)
        #expect(ticks.values.count == 4)
        #expect(abs(ticks.values[1] - 0.2) < 1e-9)
    }

    /// Round steps (1, 2 or 5 x 10^n m) from the start of the trench to no further than its
    /// end, a handful of them, every label different from its neighbours.
    @Test(arguments: [0.19, 0.3, 0.7, 1.1, 2.5, 10, 37.2, 150])
    func ticksAreRoundStepsAlongTheTrench(length: Double) {
        let ticks = AxisTicks.along(length: length)
        #expect(ticks.values.first == 0)
        #expect(ticks.values.last! <= length + 1e-9)
        #expect((3...6).contains(ticks.values.count))
        let labels = ticks.values.map { Fmt.number($0, digits: ticks.digits) }
        #expect(Set(labels).count == labels.count)
    }

    @Test func aLongTrenchReadsInWholeMetres() {
        #expect(AxisTicks.along(length: 10).digits == 0)
        #expect(AxisTicks.along(length: 10).values == [0, 2, 4, 6, 8, 10])
    }
}
