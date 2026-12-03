// swift-tools-version:5.9
// checks.install-swift (nix/native/default.nix): an executable depending on the staged Datamunge package
// (copied to ./Datamunge at build time), built by SwiftPM.
import PackageDescription

let package = Package(
    name: "consumer",
    dependencies: [.package(path: "Datamunge")],
    targets: [.executableTarget(name: "consumer", dependencies: [.product(name: "Datamunge", package: "Datamunge")])]
)
