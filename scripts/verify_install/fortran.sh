# Fortran: stage the fpm package (scripts/stage_package.py fortran; the repository an fpm git dependency
# names), then `fpm run` a fresh consumer depending on it. fpm compiles the modules and the C++ part; the
# C++23 standard and the core's flags come from the environment (FPM_CXXFLAGS/FPM_LDFLAGS), as the
# package README tells users. System core only (fpm cannot run CMake).

stage() {
  [[ -n "${FPM_STAGED:-}" ]] && return
  FPM_STAGED="$SCRATCH/staged/datamunge"
  python3 "$ROOT/scripts/stage_package.py" fortran "$FPM_STAGED" >/dev/null
  log "package tree $(du -sh "$FPM_STAGED" | cut -f1)"
}

# nixpkgs names the Fortran Package Manager fortran-fpm (its `fpm` is an unrelated Ruby tool).
FPM_BIN="$(command -v fortran-fpm || command -v fpm || true)"

fpm_env() {
  [[ -n "$FPM_BIN" ]] || die "fpm (the Fortran Package Manager) not found"
  export HOME="$SCRATCH/home" FPM_CXX="${FPM_CXX:-c++}"
  mkdir -p "$HOME"
  export FPM_CXXFLAGS="-std=c++23 -O1 $(pkg-config --cflags datamunge)"
  export FPM_LDFLAGS="$(pkg-config --libs-only-L datamunge) -Wl,-rpath,$(pkg-config --variable=libdir datamunge)"
}

verify_install() {
  stage
  fpm_env
  cd "$SCRATCH/consumer"
  mkdir -p app
  cat >fpm.toml <<TOML
name = "consumer"
[dependencies]
datamunge = { path = "../staged/datamunge" }  # fpm 0.11 needs a relative path
TOML
  cat >app/main.f90 <<'F90'
program consumer
  use datamunge
  implicit none
  type(Polynomial) :: p
  p = Polynomial([-1d0, 0d0, 1d0])
  print '(a)', p%to_tex("h")
end program consumer
F90
  log "fpm build (compiles the modules and the C++ part)"
  "$FPM_BIN" build --profile release >"$SCRATCH/build.log" 2>&1 || { tail -40 "$SCRATCH/build.log" >&2; die "fpm build failed"; }
  expect_smoke "$("$FPM_BIN" run --profile release 2>/dev/null)"
}

registry_check() {
  stage
  fpm_env
  log "fpm.toml fields (fpm registry) and the package building on its own"
  python3 - "$FPM_STAGED/fpm.toml" <<'PY' || die "fpm.toml incomplete"
import sys, tomllib
m = tomllib.load(open(sys.argv[1], "rb"))
missing = [k for k in ("name", "version", "license", "author", "maintainer", "copyright", "description", "homepage") if not m.get(k)]
if missing: sys.exit(f"fpm.toml lacks {missing}")
PY
  (cd "$FPM_STAGED" && "$FPM_BIN" build --profile release >"$SCRATCH/self-build.log" 2>&1) || { tail -30 "$SCRATCH/self-build.log" >&2; die "package build failed"; }
}
