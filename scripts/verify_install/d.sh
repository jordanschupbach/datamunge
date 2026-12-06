# D: copy the dub package (src/datamunged: the SWIG module and wrapper source; the split repository the
# DUB registry reads), and `dub run` a fresh consumer that depends on it: dub runs the package's
# preGenerateCommands (build-native.sh builds lib/libdatamunge_wrap against the core) and links the
# program with an rpath to it. The SWIG D module does not wrap Polynomial, so the smoke test uses the
# vector API its own tests use.
supports_bundled() { return 0; }
SMOKE_EXPECTED='sum=6'

stage() {
  [[ -n "${D_STAGED:-}" ]] && return
  D_STAGED="$SCRATCH/staged/datamunged"
  mkdir -p "$D_STAGED"
  (cd "$ROOT/src/datamunged" && tar --exclude=./lib --exclude=./.dub --exclude='*.a' --exclude=./swig -cf - .) | tar -xf - -C "$D_STAGED"
  log "package $(du -sh "$D_STAGED" | cut -f1)"
}

verify_install() {
  export DUB_HOME="$SCRATCH/dub" HOME="$SCRATCH/home"
  mkdir -p "$DUB_HOME" "$HOME"
  stage
  [[ "$VERIFY_MODE" == bundled ]] && export DATAMUNGE_USE_SYSTEM_LIB=0 DATAMUNGE_SOURCE_DIR="$ROOT"
  cd "$SCRATCH/consumer"
  mkdir -p source
  cat >dub.json <<JSON
{ "name": "consumer", "targetType": "executable", "dependencies": { "datamunged": { "path": "$D_STAGED" } } }
JSON
  cat >source/app.d <<'D'
import datamunge;
import std.stdio : writeln;

void main() {
    auto v = make_dvector(1.0, 2.0, 3.0);
    writeln("sum=", sum_dvector(v));
}
D
  local compiler=""
  command -v ldc2 >/dev/null && compiler="--compiler=ldc2"
  log "dub build (consumer; preGenerateCommands build the wrapper library)"
  dub build $compiler >"$SCRATCH/build.log" 2>&1 || { tail -40 "$SCRATCH/build.log" >&2; die "dub build failed"; }
  expect_smoke "$(env -u LD_LIBRARY_PATH ./consumer)"
  if [[ "$VERIFY_MODE" == bundled ]]; then
    if ldd "$D_STAGED"/lib/libdatamunge_wrap.so | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled wrapper still links a datamunge shared library"; fi
    log "bundled wrapper has no datamunge shared library dependency"
  fi
}

registry_check() {
  stage
  log "dub.json against the DUB registry's requirements"
  python3 - "$D_STAGED/dub.json" <<'PY' || die "dub.json fails registry requirements"
import json, sys
d = json.load(open(sys.argv[1]))
missing = [k for k in ("name", "description", "license", "authors", "homepage") if not d.get(k)]
if missing: sys.exit(f"dub.json lacks {missing}")
if "version" in d: sys.exit("dub.json must not set version (the registry takes it from git tags)")
print(f"{d['name']}: {d['description'][:60]}...", file=sys.stderr)
PY
  (cd "$D_STAGED" && DUB_HOME="$SCRATCH/dub" dub describe --data=target-type --data-list >/dev/null) || die "dub describe failed"
}
