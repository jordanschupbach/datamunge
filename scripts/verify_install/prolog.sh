# Prolog: archive the staged pack (scripts/stage_package.py prolog) as datamunge-0.0.1.tgz, pack_install
# it into a scratch pack directory (SWI-Prolog runs its CMakeLists.txt, installing the foreign library
# into the pack's lib/<arch>), then attach the packs and use library(datamunge).
supports_bundled() { return 0; }

release() {
  [[ -n "${PL_TARBALL:-}" ]] && return
  python3 "$ROOT/scripts/stage_package.py" prolog "$SCRATCH/release/datamunge-0.0.1" >/dev/null
  PL_TARBALL="$SCRATCH/dist/datamunge-0.0.1.tgz"
  tar -C "$SCRATCH/release" -czf "$PL_TARBALL" datamunge-0.0.1
  log "pack archive $(basename "$PL_TARBALL") ($(du -h "$PL_TARBALL" | cut -f1))"
}

verify_install() {
  release
  unset DATAMUNGE_PROLOG_LIBRARY
  [[ "$VERIFY_MODE" == bundled ]] && export DATAMUNGE_USE_SYSTEM_LIB=0 DATAMUNGE_SOURCE_DIR="$ROOT"
  local packs="$SCRATCH/packs"
  mkdir -p "$packs" "$SCRATCH/home"
  export HOME="$SCRATCH/home" CMAKE_BUILD_PARALLEL_LEVEL="${MAX_JOBS:-12}"
  log "pack_install($(basename "$PL_TARBALL"))"
  swipl -q -g "pack_install('$PL_TARBALL', [pack_directory('$packs'), interactive(false), silent(false)])" -t halt \
    >"$SCRATCH/install.log" 2>&1 || { tail -40 "$SCRATCH/install.log" >&2; die "pack_install failed"; }
  cd "$SCRATCH/consumer"
  expect_smoke "$(swipl -q -g "attach_packs('$packs', []), use_module(library(datamunge)),
    polynomial_new([-1.0, 0.0, 1.0], P), polynomial_to_tex(P, \"h\", T), writeln(T)" -t halt 2>&1)"
  if [[ "$VERIFY_MODE" == bundled ]]; then
    local so
    so="$(find "$packs" -name 'libdatamunge_prolog.so' | head -1)"
    if ldd "$so" | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled library still links a datamunge shared library"; fi
    log "bundled library has no datamunge shared library dependency"
  fi
}

registry_check() {
  release
  log "pack.pl metadata (the fields pack_install and the pack list use)"
  swipl -q -g "
    read_file_to_terms('$SCRATCH/release/datamunge-0.0.1/pack.pl', Ts, []),
    forall(member(K/A, [name/1, version/1, title/1, author/2, home/1, download/1, requires/1]),
           (   member(T, Ts), functor(T, K, A) -> true
           ;   format(user_error, 'pack.pl lacks ~w/~w~n', [K, A]), halt(1) )),
    memberchk(name(N), Ts), memberchk(version(V), Ts),
    format(user_error, 'pack ~w ~w: metadata complete~n', [N, V])" -t halt || die "pack.pl incomplete"
}
