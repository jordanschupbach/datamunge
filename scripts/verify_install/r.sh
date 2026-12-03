# R: build the source tarball (scripts/build_r_source.py, as `just package-r`), `R CMD INSTALL` it
# into a fresh library, load it from outside the repo. Self-contained mode is src/Makevars' default.
supports_bundled() { return 0; }

build_tarball() {
  [[ -n "${R_TARBALL:-}" ]] && return
  log "R CMD build"
  python3 "$ROOT/scripts/build_r_source.py" --stage "$SCRATCH/stage/datamunger" --output "$SCRATCH/dist" \
    >"$SCRATCH/build.log" 2>&1 || { tail -40 "$SCRATCH/build.log" >&2; die "R CMD build failed"; }
  R_TARBALL="$(ls "$SCRATCH"/dist/datamunger_*.tar.gz)"
}

verify_install() {
  build_tarball
  mkdir -p "$SCRATCH/lib"
  if [[ "$VERIFY_MODE" == bundled ]]; then unset DATAMUNGE_USE_SYSTEM_LIB; fi
  log "R CMD INSTALL $(basename "$R_TARBALL")"
  MAKEFLAGS="-j${MAX_JOBS:-12}" R CMD INSTALL --no-test-load -l "$SCRATCH/lib" "$R_TARBALL" >"$SCRATCH/install.log" 2>&1 ||
    { tail -60 "$SCRATCH/install.log" >&2; die "R CMD INSTALL failed"; }
  cd "$SCRATCH/consumer"
  expect_smoke "$(R_LIBS="$SCRATCH/lib" R_LIBS_USER=NULL Rscript --vanilla -e '
library(datamunger, lib.loc = Sys.getenv("R_LIBS"))
p <- Polynomial$new(c(-1, 0, 1))
cat(p$to_tex("h"), "\n")
rm(p); invisible(gc())
')"
}

registry_check() {
  build_tarball
  log "R CMD check --as-cran"
  # The check installs the package again; tests run against the installed copy.
  (cd "$SCRATCH/dist" && MAKEFLAGS="-j${MAX_JOBS:-12}" _R_CHECK_FORCE_SUGGESTS_=false R CMD check --as-cran --no-manual \
    "$R_TARBALL" >"$SCRATCH/check.log" 2>&1) || { tail -60 "$SCRATCH/check.log" >&2; die "R CMD check failed"; }
  grep -E "^Status:" "$SCRATCH/check.log" >&2 || true
  if grep -qE "^Status:.*ERROR" "$SCRATCH/check.log"; then die "R CMD check reported errors"; fi
}
