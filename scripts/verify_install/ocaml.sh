# OCaml: archive the staged opam/dune package (scripts/stage_package.py ocaml) as the release tarball,
# then do what opam does with it (`dune build -p datamunge @install`, `dune install` into a scratch
# prefix) and build a fresh dune consumer with `(libraries datamunge)` against the installed package.
supports_bundled() { return 0; }

release() {
  [[ -n "${ML_TARBALL:-}" ]] && return
  python3 "$ROOT/scripts/stage_package.py" ocaml "$SCRATCH/release/datamunge-ocaml-0.0.1" >/dev/null
  ML_TARBALL="$SCRATCH/dist/datamunge-ocaml-0.0.1.tar.gz"
  tar -C "$SCRATCH/release" -czf "$ML_TARBALL" datamunge-ocaml-0.0.1
  log "release tarball $(basename "$ML_TARBALL") ($(du -h "$ML_TARBALL" | cut -f1))"
}

verify_install() {
  release
  unset DATAMUNGE_OCAML_PACKAGE  # OCAMLPATH keeps the toolchain libraries (dune-configurator); repo paths are stripped
  [[ "$VERIFY_MODE" == bundled ]] && export DATAMUNGE_USE_SYSTEM_LIB=0 DATAMUNGE_SOURCE_DIR="$ROOT"
  mkdir -p "$SCRATCH/build" && tar -xzf "$ML_TARBALL" -C "$SCRATCH/build"
  local src="$SCRATCH/build/datamunge-ocaml-0.0.1" prefix="$SCRATCH/prefix"
  log "dune build -p datamunge @install && dune install (as opam runs it)"
  (cd "$src" && dune build -p datamunge -j "${MAX_JOBS:-12}" @install &&
    dune install -p datamunge --prefix "$prefix" --libdir "$prefix/lib") >"$SCRATCH/install.log" 2>&1 ||
    { tail -40 "$SCRATCH/install.log" >&2; die "dune build/install failed"; }
  cd "$SCRATCH/consumer"
  echo '(lang dune 3.11)' >dune-project
  echo '(executable (name main) (libraries datamunge))' >dune
  cat >main.ml <<'ML'
let () =
  let p = Datamunge.Polynomial.create_float_array [| -1.; 0.; 1. |] in
  print_endline (Datamunge.Polynomial.to_tex ~variable:"h" p)
ML
  log "dune build (consumer, OCAMLPATH=<prefix>/lib)"
  OCAMLPATH="$prefix/lib${OCAMLPATH:+:$OCAMLPATH}" dune build ./main.exe >"$SCRATCH/build.log" 2>&1 || { tail -30 "$SCRATCH/build.log" >&2; die "consumer build failed"; }
  expect_smoke "$(./_build/default/main.exe)"
  if [[ "$VERIFY_MODE" == bundled ]]; then
    if ldd ./_build/default/main.exe | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled program still links a datamunge shared library"; fi
    log "bundled program has no datamunge shared library dependency"
  fi
}

registry_check() {
  release
  log "opam lint (opam-repository's checks)"
  opam lint "$SCRATCH/release/datamunge-ocaml-0.0.1/datamunge.opam" >&2 || die "opam lint failed"
}
