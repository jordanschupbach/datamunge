# haskellPackages.datamunge: the Cabal package (src/datamungehaskell/datamunge.cabal) built from its staged
# sdist tree by the Haskell infrastructure (callCabal2nix); `pkgconfig-depends: datamunge` resolves to the
# nix-built core.
{ pkgs, datamunge, stagedSource, haskellPackages ? pkgs.haskellPackages }:
haskellPackages.callCabal2nix "datamunge" (stagedSource { lang = "haskell"; }) { inherit datamunge; }
