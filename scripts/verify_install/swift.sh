# Swift: stage the SwiftPM package (scripts/stage_package.py swift; the split repository / registry
# source archive), `swift package archive-source` it, and build a fresh consumer package that depends
# on the extracted archive with SwiftPM. System core only: SwiftPM cannot run CMake (point
# PKG_CONFIG_PATH at a core from cmake/BuildBundledCore.cmake for a static one).

archive() {
  [[ -n "${SWIFT_ZIP:-}" ]] && return
  swift_env
  python3 "$ROOT/scripts/stage_package.py" swift "$SCRATCH/staged/Datamunge" >/dev/null
  log "swift package archive-source (staged package)"
  (cd "$SCRATCH/staged/Datamunge" && swift-package archive-source --output "$SCRATCH/dist/Datamunge-0.0.1.zip" \
    >"$SCRATCH/archive.log" 2>&1) || { cat "$SCRATCH/archive.log" >&2; die "archive-source failed"; }
  SWIFT_ZIP="$SCRATCH/dist/Datamunge-0.0.1.zip"
  log "source archive $(basename "$SWIFT_ZIP") ($(du -h "$SWIFT_ZIP" | cut -f1))"
}

swift_env() {
  # The dev shell keeps the Swift toolchain off PATH (DATAMUNGE_SWIFT_ROOT); SwiftPM needs its swiftc/clang.
  # Its runtime libraries sit in lib/ (the justfile's SWIFTC passes -L/-rpath to them the same way).
  if [[ -n "${DATAMUNGE_SWIFT_ROOT:-}" ]]; then
    export PATH="$DATAMUNGE_SWIFT_ROOT/bin:$PATH"
    export LIBRARY_PATH="$DATAMUNGE_SWIFT_ROOT/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$DATAMUNGE_SWIFT_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  export HOME="$SCRATCH/home" XDG_CACHE_HOME="$SCRATCH/cache"
  mkdir -p "$HOME" "$XDG_CACHE_HOME"
}

verify_install() {
  swift_env
  archive
  mkdir -p "$SCRATCH/deps" && (cd "$SCRATCH/deps" && python3 -m zipfile -e "$SWIFT_ZIP" .)
  local dep
  dep="$(dirname "$(find "$SCRATCH/deps" -name Package.swift | head -1)")"
  cd "$SCRATCH/consumer"
  mkdir -p Sources/consumer
  cat >Package.swift <<SWIFT
// swift-tools-version:5.9
import PackageDescription
let package = Package(
    name: "consumer",
    dependencies: [.package(path: "$dep")],
    targets: [.executableTarget(name: "consumer", dependencies: [.product(name: "Datamunge", package: "Datamunge")])]
)
SWIFT
  cat >Sources/consumer/main.swift <<'SWIFT'
import Datamunge

let p = try Polynomial([-1, 0, 1])
print(try p.toTex("h"))
SWIFT
  log "swift build (consumer; SwiftPM compiles the package's C++ part)"
  swift-build -c release -j "${MAX_JOBS:-12}" -Xlinker -rpath -Xlinker "$CORE_LIBDIR" >"$SCRATCH/build.log" 2>&1 ||
    { tail -40 "$SCRATCH/build.log" >&2; die "swift build failed"; }
  expect_smoke "$(.build/release/consumer)"
}

registry_check() {
  swift_env
  archive
  log "swift package dump-package / describe (manifest validity)"
  (cd "$SCRATCH/staged/Datamunge" && swift-package dump-package >/dev/null && swift-package describe >&2) ||
    die "manifest invalid"
}
