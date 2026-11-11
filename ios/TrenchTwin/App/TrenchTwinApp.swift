import SwiftUI

@main
struct TrenchTwinApp: App {
    @State private var store = ScanStore()

    var body: some Scene {
        WindowGroup {
            ScansView()
                .environment(store)
        }
    }
}
