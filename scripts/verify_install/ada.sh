# Ada: stage the Alire crate (scripts/stage_package.py ada), then in a fresh binary crate `alr with` it
# (pinned to the staged directory, as an index release would be fetched) and `alr build`: Alire runs the
# crate's pre-build actions (CMake builds libdatamunge_ada) and gprbuild links the program against it.
# The external GNAT/gprbuild of the dev shell is the toolchain.
supports_bundled() { return 0; }

# Settings (with the downloaded community index, which defines the external toolchain crates) are cached in
# build/alire-settings; the crate under test is pinned to the staged copy, never fetched.
alr_cmd() { alr -n --settings="$ROOT/build/alire-settings" "$@"; }

stage() {
  [[ -n "${ADA_STAGED:-}" ]] && return
  ADA_STAGED="$SCRATCH/staged/datamunge"
  python3 "$ROOT/scripts/stage_package.py" ada "$ADA_STAGED" >/dev/null
  log "crate $(du -sh "$ADA_STAGED" | cut -f1)"
}

alr_setup() {
  export HOME="$SCRATCH/home"
  mkdir -p "$HOME" "$ROOT/build/alire-settings"
  alr_cmd settings --global --set toolchain.assistant false >/dev/null
}

verify_install() {
  stage
  alr_setup
  [[ "$VERIFY_MODE" == bundled ]] && export DATAMUNGE_USE_SYSTEM_LIB=0 DATAMUNGE_SOURCE_DIR="$ROOT"
  cd "$SCRATCH"
  rm -rf consumer
  alr_cmd init --bin consumer >"$SCRATCH/init.log" 2>&1 || { cat "$SCRATCH/init.log" >&2; die "alr init failed"; }
  cd consumer
  alr_cmd with datamunge --use="$ADA_STAGED" >"$SCRATCH/with.log" 2>&1 || { cat "$SCRATCH/with.log" >&2; die "alr with failed"; }
  cat >src/consumer.adb <<'ADA'
with Ada.Text_IO;
with Datamunge; use Datamunge;

procedure Consumer is
   Coeffs : Long_Float_Vector;
begin
   Coeffs.Append (-1.0);
   Coeffs.Append (0.0);
   Coeffs.Append (1.0);
   Ada.Text_IO.Put_Line (To_Tex (New_Polynomial (Coeffs).all, "h"));
end Consumer;
ADA
  log "alr build (pre-build actions build the C++ part; gprbuild links the program)"
  CMAKE_BUILD_PARALLEL_LEVEL="${MAX_JOBS:-12}" alr_cmd build >"$SCRATCH/build.log" 2>&1 ||
    { tail -40 "$SCRATCH/build.log" >&2; die "alr build failed"; }
  expect_smoke "$(./bin/consumer)"
  if [[ "$VERIFY_MODE" == bundled ]]; then
    if ldd "$ADA_STAGED/build/native/libdatamunge_ada.so" | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled library still links a datamunge shared library"; fi
    log "bundled C++ part has no datamunge shared library dependency"
  fi
}

registry_check() {
  stage
  alr_setup
  log "alr show (manifest validity) and the community index's required fields"
  (cd "$ADA_STAGED" && alr_cmd show >&2) || die "alr show failed"
  python3 - "$ADA_STAGED/alire.toml" <<'PY' || die "alire.toml fails the community index requirements"
import sys, tomllib
m = tomllib.load(open(sys.argv[1], "rb"))
missing = [k for k in ("name", "description", "version", "authors", "maintainers", "maintainers-logins", "licenses", "website", "tags") if not m.get(k)]
if missing: sys.exit(f"alire.toml lacks {missing}")
if len(m["description"]) > 72: sys.exit("description longer than 72 characters")
PY
}
