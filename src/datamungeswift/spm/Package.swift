// swift-tools-version:5.9
// The SwiftPM package of the Rosetta-generated Swift binding (see plans/native-packaging.md), staged by
// scripts/stage_package.py swift over the generated package Datamunge/: SwiftPM compiles the generated
// C++ parts in Sources/CDatamunge (C++23) and links the installed datamunge library, which the system
// library target CDatamungeCore finds through pkg-config (datamunge.pc on PKG_CONFIG_PATH). The installed
// library is shared: run programs with it on the loader path, or link with -Xlinker -rpath.
import PackageDescription

let package = Package(
    name: "Datamunge",
    products: [.library(name: "Datamunge", targets: ["Datamunge"])],
    targets: [
        .systemLibrary(name: "CDatamungeCore", path: "Sources/CDatamungeCore", pkgConfig: "datamunge"),
        .target(
            name: "CDatamunge",
            dependencies: ["CDatamungeCore"],
            path: "Sources/CDatamunge",
            exclude: ["module.modulemap", "datamunge.h"],
            publicHeadersPath: "include",
            cxxSettings: [.headerSearchPath(".")],
            linkerSettings: [.linkedLibrary("stdc++", .when(platforms: [.linux]))]
        ),
        .target(name: "Datamunge", dependencies: ["CDatamunge"], path: "Sources/Datamunge"),
    ],
    swiftLanguageVersions: [.v5],
    cxxLanguageStandard: .cxx2b
)
