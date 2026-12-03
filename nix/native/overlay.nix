# overlays.default: the datamunge core and the bindings built by their ecosystems' nixpkgs builders
# (nix/native), placed in each ecosystem's package set so downstream flakes consume them the native Nix way:
#
#   pkgs.datamunge                         the C++ core (CMake package and pkg-config)
#   pkgs.luaPackages.datamunge, pkgs.lua54Packages.datamunge
#   pkgs.perlPackages.Datamunge            pkgs.ocamlPackages.datamunge
#   pkgs.haskellPackages.datamunge         pkgs.octavePackages.datamunge
#   pkgs.sbclPackages.datamunge
#   pkgs.datamunge-<lang> for the rest (ruby gem, go module, rust crate, java jar, d, julia, ada, fortran,
#   pascal, objc, tcl, cobol, apl, guile, csharp/vb NuGet sources, php Composer artifact, prolog pack)
#
# The packages are built against the toolchains of the nixpkgs being extended (`prev`).
final: prev:
let
  datamunge = import ../datamunge.nix { pkgs = prev; };
  native = import ./. { pkgs = prev; inherit datamunge; };
  p = native.packages;
  topLevel = [ "ruby" "go" "rust" "java" "d" "julia" "ada" "fortran" "pascal" "objc" "tcl" "cobol" "apl" "guile"
               "csharp" "vb" "php" "prolog" ];
in
{
  inherit datamunge;
  luaPackages = prev.luaPackages // { datamunge = p.lua; };
  lua54Packages = prev.lua54Packages // { datamunge = p.lua; };
  perlPackages = prev.perlPackages // { Datamunge = p.perl; };
  ocamlPackages = prev.ocamlPackages.overrideScope (_: _: { datamunge = p.ocaml; });
  haskellPackages = prev.haskellPackages.extend (_: _: { datamunge = p.haskell; });
  octavePackages = prev.octavePackages // { datamunge = p.octave; };
  sbclPackages = prev.sbclPackages // { datamunge = p.lisp; };
}
// builtins.listToAttrs (map (lang: { name = "datamunge-${lang}"; value = p.${lang}; }) topLevel)
