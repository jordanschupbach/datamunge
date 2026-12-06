# Pascal: stage the fpmake package (scripts/stage_package.py pascal), build its source archive
# (`fpmake archive`, what fppkg repositories serve), unpack that and `fpc fpmake.pp && ./fpmake install`
# it as fppkg would (the build runs CMake for the C++ part, which is installed beside the unit), then
# compile a consumer against the installed unit.
supports_bundled() { return 0; }

stage() {
  [[ -n "${PAS_STAGED:-}" ]] && return
  PAS_STAGED="$SCRATCH/staged/datamunge"
  python3 "$ROOT/scripts/stage_package.py" pascal "$PAS_STAGED" >/dev/null
  log "package tree $(du -sh "$PAS_STAGED" | cut -f1)"
}

fpc_env() {
  FPC_BASE="$(dirname "$(readlink -f "$(command -v fpc)")")/../lib/fpc/$(fpc -iV)"
  FPC_TARGET="$(fpc -iTP)-$(fpc -iTO)"
  compile_fpmake "$PAS_STAGED"
}

compile_fpmake() {
  (cd "$1" && fpc -v0 fpmake.pp >"$SCRATCH/fpmake.log" 2>&1) || { cat "$SCRATCH/fpmake.log" >&2; die "compiling fpmake.pp failed"; }
}

archive() {
  [[ -n "${PAS_ARCHIVE:-}" ]] && return
  (cd "$PAS_STAGED" && ./fpmake archive --globalunitdir="$FPC_BASE") >"$SCRATCH/archive.log" 2>&1 ||
    { tail -20 "$SCRATCH/archive.log" >&2; die "fpmake archive failed"; }
  PAS_ARCHIVE="$(ls "$PAS_STAGED"/datamunge-*.source.zip 2>/dev/null | head -1)"
  [[ -n "$PAS_ARCHIVE" ]] || { ls "$PAS_STAGED" >&2; die "no source archive produced"; }
  log "archive $(basename "$PAS_ARCHIVE") ($(du -h "$PAS_ARCHIVE" | cut -f1))"
}

verify_install() {
  stage
  fpc_env
  [[ "$VERIFY_MODE" == bundled ]] && export DATAMUNGE_USE_SYSTEM_LIB=0 DATAMUNGE_SOURCE_DIR="$ROOT"
  archive
  rm -rf "$SCRATCH/unpacked" && mkdir -p "$SCRATCH/unpacked"
  (cd "$SCRATCH/unpacked" && unzip -q "$PAS_ARCHIVE") || die "unzip failed"
  compile_fpmake "$SCRATCH/unpacked"
  log "fpmake install from the archive (CMake builds the C++ part; fpc compiles the unit)"
  (cd "$SCRATCH/unpacked" && CMAKE_BUILD_PARALLEL_LEVEL="${MAX_JOBS:-12}" ./fpmake install --globalunitdir="$FPC_BASE" \
     --prefix="$SCRATCH/prefix") >"$SCRATCH/install.log" 2>&1 || { tail -30 "$SCRATCH/install.log" >&2; die "fpmake install failed"; }
  local units="$SCRATCH/prefix/lib/fpc/$(fpc -iV)/units/$FPC_TARGET/datamunge"
  [[ -f "$units/datamunge.ppu" ]] || die "no datamunge.ppu installed in $units"
  cd "$SCRATCH/consumer"
  cat >consumer.pas <<'PAS'
program Consumer;
{$mode objfpc}{$H+}
uses Datamunge;
begin
  WriteLn(TPolynomial.Create([-1.0, 0.0, 1.0]).ToTex('h'));
end.
PAS
  fpc -v0 -Fu"$units" -Fl"$units" -k-rpath -k"$units" consumer.pas >"$SCRATCH/consumer.log" 2>&1 ||
    { cat "$SCRATCH/consumer.log" >&2; die "consumer compile failed"; }
  expect_smoke "$(./consumer)"
  if [[ "$VERIFY_MODE" == bundled ]]; then
    if ldd "$units/libdatamunge_pascal.so" | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled library still links a datamunge shared library"; fi
    log "bundled C++ part has no datamunge shared library dependency"
  fi
}

registry_check() {
  stage
  fpc_env
  log "fpmake archive (the source archive fppkg repositories serve) and package metadata"
  archive
  unzip -l "$PAS_ARCHIVE" | grep -q "native/.*\.cpp" || die "archive lacks the C++ sources"
  for field in Version Author License HomepageURL Description; do
    grep -q "P\.$field :=" "$PAS_STAGED/fpmake.pp" || die "fpmake.pp sets no $field"
  done
}
