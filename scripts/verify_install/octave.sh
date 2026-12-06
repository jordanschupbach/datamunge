# Octave: archive the staged package (scripts/stage_package.py octave: DESCRIPTION, COPYING, inst/
# with the classdef package, src/ with the parts and Makefile) as the release tarball, `pkg install`
# it into a scratch prefix (its src/Makefile compiles __datamunge__.oct), then `pkg load datamunge`.
supports_bundled() { return 0; }

release() {
  [[ -n "${OCT_TARBALL:-}" ]] && return
  python3 "$ROOT/scripts/stage_package.py" octave "$SCRATCH/release/datamunge-0.0.1" >/dev/null
  OCT_TARBALL="$SCRATCH/dist/datamunge-0.0.1.tar.gz"
  tar -C "$SCRATCH/release" -czf "$OCT_TARBALL" datamunge-0.0.1
  log "package tarball $(basename "$OCT_TARBALL") ($(du -h "$OCT_TARBALL" | cut -f1))"
}

verify_install() {
  release
  unset DATAMUNGE_OCTAVE_PATH OCTAVE_PATH
  [[ "$VERIFY_MODE" == bundled ]] && export DATAMUNGE_USE_SYSTEM_LIB=0 DATAMUNGE_SOURCE_DIR="$ROOT"
  local prefix="$SCRATCH/octave-packages"
  mkdir -p "$prefix" "$SCRATCH/home"
  export HOME="$SCRATCH/home" MAKEFLAGS="-j${MAX_JOBS:-12}"
  log "pkg install $(basename "$OCT_TARBALL")"
  octave-cli --no-gui --norc --eval "
    pkg('prefix', '$prefix', '$prefix');
    pkg('local_list', '$prefix/octave_packages');
    pkg('install', '-local', '-verbose', '$OCT_TARBALL');
  " >"$SCRATCH/install.log" 2>&1 || { tail -40 "$SCRATCH/install.log" >&2; die "pkg install failed"; }
  cd "$SCRATCH/consumer"
  expect_smoke "$(octave-cli --no-gui --norc --eval "
    pkg('local_list', '$prefix/octave_packages');
    pkg load datamunge
    p = datamunge.Polynomial([-1 0 1]);
    disp(p.to_tex('h'));
  " 2>&1)"
  if [[ "$VERIFY_MODE" == bundled ]]; then
    local oct
    oct="$(find "$prefix" -name '__datamunge__.oct' | head -1)"
    if ldd "$oct" | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled module still links a datamunge shared library"; fi
    log "bundled module has no datamunge shared library dependency"
  fi
}

registry_check() {
  release
  log "DESCRIPTION against Octave Packages' requirements"
  python3 - "$SCRATCH/release/datamunge-0.0.1" <<'PY' || die "package fails the index requirements"
import pathlib, sys
root = pathlib.Path(sys.argv[1])
fields = {}
for line in (root / "DESCRIPTION").read_text().splitlines():
    if line and not line[0].isspace() and ":" in line:
        key, value = line.split(":", 1)
        fields[key.strip().lower()] = value.strip()
missing = [f for f in ("name", "version", "date", "author", "maintainer", "title", "description", "categories", "license", "url") if not fields.get(f)]
if missing: sys.exit(f"DESCRIPTION lacks {missing}")
if fields["name"] != fields["name"].lower(): sys.exit("Name must be lowercase")
for required in ("COPYING", "inst", "src/Makefile"):
    if not (root / required).exists(): sys.exit(f"missing {required}")
print(f"{fields['name']} {fields['version']}: {fields['title']}", file=sys.stderr)
PY
}
