# A binding whose native install is its CMake project from the staged source release (Tcl, COBOL, APL,
# Guile): the standard cmake setup hook, linking the nix-built core (pkg-config/CMake package).
{ pkgs, datamunge, stagedSource, lang, mkDerivation ? pkgs.stdenv.mkDerivation, nativeInputs ? [ ], inputs ? [ ], extraCmakeFlags ? [ ],
  description }:
mkDerivation {
  pname = "datamunge-${lang}";
  version = "0.0.1";
  src = stagedSource { inherit lang; };
  nativeBuildInputs = [ pkgs.cmake pkgs.pkg-config ] ++ nativeInputs;
  buildInputs = [ datamunge pkgs.arrow-cpp ] ++ inputs;
  cmakeFlags = [ "-DCMAKE_INSTALL_LIBDIR=lib" "-DDATAMUNGE_USE_SYSTEM_LIB=ON" ] ++ extraCmakeFlags;
  meta = {
    inherit description;
    license = pkgs.lib.licenses.mit;
    platforms = pkgs.lib.platforms.unix;
  };
}
