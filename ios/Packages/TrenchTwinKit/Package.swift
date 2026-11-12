// swift-tools-version: 6.2
import PackageDescription

// Platform-independent core of the TrenchTwin iOS app: API models, the HTTP client,
// the PLY writer and the TTP1 point-buffer decoder. No ARKit or UIKit here, so the
// tests run on the Mac with `swift test`.
let package = Package(
    name: "TrenchTwinKit",
    platforms: [.iOS(.v26), .macOS(.v26)],
    products: [
        .library(name: "TrenchTwinKit", targets: ["TrenchTwinKit"])
    ],
    targets: [
        .target(name: "TrenchTwinKit"),
        .testTarget(
            name: "TrenchTwinKitTests",
            dependencies: ["TrenchTwinKit"],
            resources: [.copy("Fixtures")]
        ),
    ]
)
