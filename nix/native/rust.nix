# The datamunge crate (src/datamungerust/datamunge, staged with its native sources as `cargo package` ships
# it) and a binary crate depending on it (nix/native/rust-consumer), built by rustPlatform.buildRustPackage
# with the crate's build.rs compiling the wrapper and linking the nix-built core through pkg-config.
{ pkgs, datamunge, stagedSource }:
let
  crate = stagedSource { lang = "rust"; };
  consumer = pkgs.rustPlatform.buildRustPackage {
    pname = "datamunge-consumer";
    version = "0.0.1";
    src = ./rust-consumer;
    postUnpack = ''
      cp -r ${crate} "$sourceRoot/datamunge" && chmod -R u+w "$sourceRoot/datamunge"
    '';
    cargoLock.lockFile = ./rust-consumer/Cargo.lock;
    nativeBuildInputs = [ pkgs.pkg-config ];
    buildInputs = [ datamunge ];
    doCheck = false;
  };
in
crate.overrideAttrs (old: {
  passthru = (old.passthru or { }) // { inherit consumer; };
})
