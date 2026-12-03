# The SwiftPM package Datamunge (staged from src/datamungeswift with the manifest in src/datamungeswift/spm)
# and an executable depending on it (nix/native/swift-consumer), built with SwiftPM from the Swift
# toolchain's nixpkgs: the package's C++ target compiles the wrapper and its system-library target links
# the nix-built core through pkg-config.
{ pkgs, datamunge, stagedSource, swiftPackages }:
let
  package = stagedSource { lang = "swift"; };
  consumer = swiftPackages.stdenv.mkDerivation {
    pname = "datamunge-swift-consumer";
    version = "0.0.1";
    src = ./swift-consumer;
    postUnpack = ''
      cp -r ${package} "$sourceRoot/Datamunge" && chmod -R u+w "$sourceRoot/Datamunge"
    '';
    nativeBuildInputs = [ swiftPackages.swift swiftPackages.swiftpm pkgs.pkg-config ];
    buildInputs = [ datamunge ];
    dontUseSwiftpmBuild = true;
    buildPhase = ''
      runHook preBuild
      export HOME="$TMPDIR"
      swift-build -c release --disable-sandbox -j $NIX_BUILD_CORES \
        -Xlinker -rpath -Xlinker "$(pkg-config --variable=libdir datamunge)"
      runHook postBuild
    '';
    installPhase = ''
      runHook preInstall
      install -Dm755 "$(swift-build -c release --show-bin-path)/consumer" "$out/bin/consumer"
      runHook postInstall
    '';
  };
in
package.overrideAttrs (old: {
  passthru = (old.passthru or { }) // { inherit consumer; };
})
