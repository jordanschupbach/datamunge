# The datamunge pub package (staged from src/datamungedart with the template in src/datamungedart/pub) and
# an app depending on it (nix/native/dart-consumer), built offline by buildDartApplication from the app's
# pubspec.lock: `dart build cli` runs the package's build hook, which compiles the native library against
# the nix-built core (pkg_config_path user define) and bundles it beside the executable.
{ pkgs, datamunge, stagedSource, dart ? pkgs.dart }:
let
  package = stagedSource { lang = "dart"; };
  # The app with the package at ./datamunge, its path dependency (pub2nix resolves it against src), and
  # the pkg-config user define of the package's build hook.
  consumerSource = pkgs.runCommand "datamunge-dart-consumer-source" { } ''
    cp -r ${./dart-consumer} "$out" && chmod -R u+w "$out"
    cp -r ${package} "$out/datamunge"
    printf '%s\n' 'hooks:' '  user_defines:' '    datamunge:' '      pkg_config_path: ${datamunge}/lib/pkgconfig' >> "$out/pubspec.yaml"
  '';
  consumer = pkgs.buildDartApplication {
    pname = "datamunge-dart-consumer";
    version = "0.0.1";
    src = consumerSource;
    inherit dart;
    pubspecLock = pkgs.lib.importJSON ./dart-consumer/pubspec.lock.json;
    # native_toolchain_c locates the C compiler (clang on Linux) with `which`.
    nativeBuildInputs = [ pkgs.pkg-config pkgs.which pkgs.clang ];
    buildInputs = [ datamunge ];
    buildPhase = ''
      runHook preBuild
      dart build cli --target bin/consumer.dart --output "$TMPDIR/bundle"
      runHook postBuild
    '';
    installPhase = ''
      runHook preInstall
      mkdir -p "$out"
      cp -r "$TMPDIR"/bundle/bundle/. "$out/"
      runHook postInstall
    '';
  };
in
package.overrideAttrs (old: {
  passthru = (old.passthru or { }) // { inherit consumer; };
})
