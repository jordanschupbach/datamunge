{
  lib,
  buildNpmPackage,
  fetchNpmDeps,
  pkg-config,
  datamunge,
  ...
}:

buildNpmPackage (finalAttrs: {

  name = "datamungejs";
  packageName = "datamungejs";
  version = "0.0.1";
  src = import ./source.nix { inherit lib; };
  # The dependency fetch gets its own call: buildNpmPackage would pass it the prePatch hook below, which
  # needs node (not in the fetcher).
  npmDeps = fetchNpmDeps {
    name = "datamungejs-npm-deps";
    inherit (finalAttrs) src;
    hash = "sha256-3AVJuVdQXXQ9oYoT0Zh9s0hwQMDTFsXyd90sCBTO4aw=";
  };
  nativeBuildInputs = [ pkg-config ];
  buildInputs = [ datamunge ];
  # Link the nix-built core instead of recompiling it here (see setup.js).
  env.DATAMUNGE_USE_SYSTEM_LIB = "1";
  meta = {
    description = "JavaScript (N-API) bindings for the datamunge C++ library.";
    license = lib.licenses.mit;
  };
  # npm rebuild runs during the dependency hook, before the build script. Generate
  # binding.gyp first so it uses this build's core paths, including after a Nix GC.
  prePatch = "node setup.js";

  # npm pack honours .gitignore (which ignores build/), so the compiled addon that index.js
  # loads is left out of the installed package; copy it in.
  postInstall = ''
    addonDir="$out/lib/node_modules/@datamunge/datamungejs/build/Release"
    mkdir -p "$addonDir"
    cp build/Release/datamungejs.node "$addonDir/"
  '';
  production = true;
  bypassCache = true;
  reconstructLock = true;
  # buildCommands = [ "npm run build" ];
  # postPatch = "npm run build && cp -r build $out";

})
