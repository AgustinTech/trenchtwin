import Testing
import TrenchTwinKit
import UIKit

@testable import TrenchTwin

struct ScanRowTests {
    /// The row leads with an SF Symbol for where the scan stands: one for a scan still being
    /// analysed, one for a finished 3D model, one for an analysis that failed. Each must be a
    /// real system symbol, or the tile would render blank.
    @Test func eachStateHasItsOwnSystemSymbol() {
        let analysing = ScanRow.symbol(for: .processing)
        #expect(ScanRow.symbol(for: .queued) == analysing)
        let symbols = [analysing, ScanRow.symbol(for: .done), ScanRow.symbol(for: .failed)]
        #expect(Set(symbols).count == 3)
        for name in symbols {
            #expect(UIImage(systemName: name) != nil, "\(name) is not an SF Symbol")
        }
    }
}
