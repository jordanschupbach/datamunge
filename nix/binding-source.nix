# The staged native package of one binding (scripts/stage_package.py <lang>), the `src` of its nixpkgs
# native-builder derivation (plans/native-packaging.md). The source is narrowed to what staging reads —
# the binding's directory, its generated wrapper parts, the stager, cmake/ and LICENSE — so an edit
# elsewhere in the repository does not rebuild the package.
#
#   stagedSource = import ./binding-source.nix { inherit pkgs; };
#   src = stagedSource { lang = "lua"; };                 # src/datamungelua, src/datamunge_lua_wrap*.cpp
#   src = stagedSource { lang = "objc"; binding = "datamungeobjc"; stem = "datamunge_objc_wrap"; };
{ pkgs }:
{
  lang,
  binding ? "datamunge${lang}",
  stem ? "datamunge_${lang}_wrap",
}:
let
  lib = pkgs.lib;
  fs = lib.fileset;
  root = ../.;
  parts = fs.fileFilter (file: lib.hasPrefix stem file.name && file.hasExt "cpp") (root + "/src");
  source = fs.toSource {
    inherit root;
    fileset = fs.unions [
      (root + "/scripts/stage_package.py")
      (root + "/cmake")
      (root + "/LICENSE")
      (root + "/src/${binding}")
      parts
    ];
  };
in
pkgs.runCommand "datamunge-${lang}-staged-0.0.1" { nativeBuildInputs = [ pkgs.python3 ]; } ''
  cp -r ${source} source && chmod -R u+w source
  python3 source/scripts/stage_package.py ${lang} "$out" >/dev/null
''
