# Haskell: `cabal sdist` the staged package (scripts/stage_package.py haskell; the generated C++ parts
# in cbits/), then build and run a fresh consumer whose cabal.project names the sdist tarball, as a
# Hackage download would be, with no package repository (base, containers and bytestring come with
# GHC). cabal compiles the C++ part and links the core through pkg-config. System core only (point
# PKG_CONFIG_PATH at a core from cmake/BuildBundledCore.cmake for a static one).

sdist() {
  [[ -n "${HS_SDIST:-}" ]] && return
  python3 "$ROOT/scripts/stage_package.py" haskell "$SCRATCH/staged" >/dev/null
  log "cabal sdist (staged package)"
  (cd "$SCRATCH/staged" && cabal sdist -o "$SCRATCH/dist" >"$SCRATCH/sdist.log" 2>&1) ||
    { cat "$SCRATCH/sdist.log" >&2; die "cabal sdist failed"; }
  HS_SDIST="$SCRATCH/dist/datamunge-0.0.1.tar.gz"
  log "sdist $(basename "$HS_SDIST") ($(du -h "$HS_SDIST" | cut -f1))"
}

verify_install() {
  export CABAL_DIR="$SCRATCH/cabal"
  unset GHC_PACKAGE_PATH GHC_ENVIRONMENT
  sdist
  mkdir -p "$CABAL_DIR" && : >"$CABAL_DIR/config"
  cd "$SCRATCH/consumer"
  cat >consumer.cabal <<'CABAL'
cabal-version: 3.0
name:          consumer
version:       1
executable consumer
  main-is:          Main.hs
  build-depends:    base, datamunge
  default-language: Haskell2010
  ghc-options:      -threaded
CABAL
  cat >cabal.project <<PROJECT
packages: . $HS_SDIST
active-repositories: :none
package datamunge
  ghc-options: -O0
PROJECT
  cat >Main.hs <<'HS'
import qualified Datamunge as DM

main :: IO ()
main = do
  p <- DM.newPolynomialCoeffs [-1, 0, 1]
  DM.polynomialToTexWithVariable p "h" >>= putStrLn
HS
  log "cabal build (consumer; compiles the package's C++ part)"
  cabal build -j"${MAX_JOBS:-12}" --ghc-options=-optl-Wl,-rpath,"$CORE_LIBDIR" >"$SCRATCH/build.log" 2>&1 ||
    { tail -40 "$SCRATCH/build.log" >&2; die "cabal build failed"; }
  expect_smoke "$(cabal -v0 run consumer 2>"$SCRATCH/run.log")"
}

registry_check() {
  sdist
  log "cabal check (Hackage's upload checks)"
  (cd "$SCRATCH/staged" && cabal check) >&2 || die "cabal check failed"
}
