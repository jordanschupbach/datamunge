# Shared by the languages whose native install is the binding's CMake project from its source release
# (Tcl, COBOL, APL: no package manager in those ecosystems). cmake_source_install <stage-lang> stages the
# release (scripts/stage_package.py), configures, builds and installs it into $SCRATCH/prefix, in the
# verify mode's core mode, and sets CMAKE_PREFIX_DIR.
supports_bundled() { return 0; }

cmake_source_install() {
  local lang="$1" staged="$SCRATCH/staged/datamunge-$1" system_lib=ON
  python3 "$ROOT/scripts/stage_package.py" "$lang" "$staged" >/dev/null
  log "source release $(du -sh "$staged" | cut -f1)"
  [[ "$VERIFY_MODE" == bundled ]] && { system_lib=OFF; export DATAMUNGE_SOURCE_DIR="$ROOT"; }
  log "cmake configure/build/install"
  { cmake -S "$staged" -B "$SCRATCH/build" -DCMAKE_BUILD_TYPE=Release -DDATAMUNGE_USE_SYSTEM_LIB=$system_lib \
      -DCMAKE_INSTALL_PREFIX="$SCRATCH/prefix" -DCMAKE_INSTALL_LIBDIR=lib &&
    cmake --build "$SCRATCH/build" --parallel "${MAX_JOBS:-12}" &&
    cmake --install "$SCRATCH/build"; } >"$SCRATCH/install.log" 2>&1 || { tail -30 "$SCRATCH/install.log" >&2; die "CMake build/install failed"; }
  CMAKE_PREFIX_DIR="$SCRATCH/prefix"
}

expect_unbundled() { # expect_unbundled <installed library>
  [[ "$VERIFY_MODE" == bundled ]] || return 0
  if ldd "$1" | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled library still links a datamunge shared library"; fi
  log "bundled library has no datamunge shared library dependency"
}

registry_check() {
  log "no package registry for $VERIFY_LANG: the CMake source release is the native install"
  [[ -f "$ROOT/src/datamunge$VERIFY_LANG/README.md" ]] || die "src/datamunge$VERIFY_LANG/README.md missing (install instructions)"
}
