import Foundation
import Testing

@testable import TrenchTwinKit

func fixture(_ name: String) throws -> Data {
    let url = try #require(Bundle.module.url(forResource: "Fixtures/\(name)", withExtension: nil))
    return try Data(contentsOf: url)
}

@Suite("API models")
struct ModelsTests {
    // The fixture is a real `analysis_to_dict` output of `trenchtwin demo`, trimmed, wrapped
    // in the scan summary documented in docs/api.md.
    @Test func decodesFinishedScan() throws {
        let scan = try TrenchTwinJSON.decoder.decode(Scan.self, from: fixture("scan_done.json"))
        #expect(scan.status == .done)
        #expect(scan.qaStatus == .warn)
        #expect(scan.metrics?.qaCounts == QACounts(pass: 11, warn: 1, fail: 0))
        let analysis = try #require(scan.analysis)
        #expect(analysis.utilities.map(\.id) == ["U1", "U2"])
        #expect(analysis.qa.count == 12)
        #expect(analysis.qa.filter { $0.status == .warn }.map(\.id) == ["safety.shoring"])
        #expect(abs(analysis.geometry.length - 10) < 0.01)
        #expect(analysis.geometry.outlineLocal.first == analysis.geometry.outlineLocal.last)
        let profile = analysis.geometry.profile
        #expect(profile.stations.count == profile.depth.count)
    }

    @Test func olderSummariesWithoutOptionalMetricsDecode() throws {
        let json = Data(
            """
            {"id":"0123456789","name":"old","filename":"a.xyz","created_at":"2026-01-02T03:04:05Z",
             "status":"done","error":null,"n_points":10,"crs":null,"qa_status":"pass",
             "metrics":{"length_m":2.0,"depth_mean_m":1.0,"volume_m3":1.6,"utilities":0}}
            """.utf8)
        let scan = try TrenchTwinJSON.decoder.decode(Scan.self, from: json)
        #expect(scan.metrics?.depthMaxM == nil)
        #expect(scan.metrics?.qaCounts == nil)
        #expect(scan.analysis == nil)
    }

    @Test(arguments: [
        ("2026-11-11T22:33:12.123456+00:00", 1_794_436_392.123),
        ("2026-11-11T22:33:12+00:00", 1_794_436_392.0),
        ("2026-11-11T22:33:12Z", 1_794_436_392.0),
        ("2026-11-11T23:33:12.5+01:00", 1_794_436_392.5),
    ])
    func parsesPythonISODates(raw: String, epoch: Double) throws {
        let date = try #require(TrenchTwinJSON.parseDate(raw))
        #expect(abs(date.timeIntervalSince1970 - epoch) < 0.0005)
    }

    @Test func rejectsGarbageDates() {
        #expect(TrenchTwinJSON.parseDate("yesterday") == nil)
    }

    // The server marks a search that did not run with a null `utilities.detected` value, and
    // says why with the geometry check that failed.
    @Test(arguments: [
        ("geometry.open_top", Analysis.PipeSearchSkipReason.openingCovered),
        ("geometry.footprint", .irregularFootprint),
        ("geometry.other", .unstated),
    ])
    func pipeSearchSkipReasonIsTheFailedGeometryCheck(
        check: String, reason: Analysis.PipeSearchSkipReason
    ) throws {
        let scan = try TrenchTwinJSON.decoder.decode(Scan.self, from: fixture("scan_done.json"))
        var analysis = try #require(scan.analysis)
        #expect(analysis.pipeSearchSkipReason == nil)
        analysis.qa = analysis.qa.map { check in
            var check = check
            if check.id == "utilities.detected" { check.value = nil }
            return check
        }
        analysis.qa.append(
            QACheck(id: check, title: "", status: .fail, value: nil, limit: "", unit: "", message: ""))
        #expect(analysis.pipeSearchSkipReason == reason)
    }

    @Test func qaStatusOrdersFromBestToWorst() {
        #expect(QAStatus.allCases.sorted() == [.pass, .warn, .fail])
        #expect([QAStatus.pass, .fail, .warn].max() == .fail)
    }
}
