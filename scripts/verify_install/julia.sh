# Julia: snapshot the package directory into a scratch git repository (at the same subdirectory as
# in the real repository), `Pkg.add(url=..., subdir="src/datamungejulia")` it into a scratch depot
# (Pkg installs only that subtree and runs deps/build.jl, which builds the native library with
# CMake), then `using Datamunge` from outside the repository.
supports_bundled() { return 0; }
SUBDIR=src/datamungejulia

verify_install() {
  unset DATAMUNGE_JULIA_LIBRARY JULIA_LOAD_PATH JULIA_PROJECT
  export JULIA_DEPOT_PATH="$SCRATCH/depot" JULIA_PKG_PRECOMPILE_AUTO=0
  [[ "$VERIFY_MODE" == bundled ]] && export DATAMUNGE_USE_SYSTEM_LIB=0 DATAMUNGE_SOURCE_DIR="$ROOT"
  mkdir -p "$SCRATCH/repo/$SUBDIR"
  cp -a "$ROOT/$SUBDIR/." "$SCRATCH/repo/$SUBDIR/"
  rm -rf "$SCRATCH/repo/$SUBDIR/deps/build" "$SCRATCH/repo/$SUBDIR"/deps/datamunge.*
  (cd "$SCRATCH/repo" && git init -q && git add -A && git -c user.name=verify -c user.email=verify@localhost commit -qm snapshot)
  log "package tree $(du -sh "$SCRATCH/repo/$SUBDIR" | cut -f1)"
  cd "$SCRATCH/consumer"
  log "Pkg.add(url=<snapshot>, subdir=\"$SUBDIR\") (runs deps/build.jl)"
  CMAKE_BUILD_PARALLEL_LEVEL="${MAX_JOBS:-12}" julia --startup-file=no --project=. -e "
    using Pkg
    Pkg.offline(true)
    Pkg.add(url = \"$SCRATCH/repo\", subdir = \"$SUBDIR\")
  " >"$SCRATCH/install.log" 2>&1 || { tail -40 "$SCRATCH/install.log" >&2; die "Pkg.add failed"; }
  expect_smoke "$(julia --startup-file=no --project=. -e '
using Datamunge
p = Datamunge.Polynomial([-1.0, 0.0, 1.0])
println(to_tex(p, "h"))
')"
  if [[ "$VERIFY_MODE" == bundled ]]; then
    local so
    so="$(find "$SCRATCH/depot/packages/Datamunge" -path '*/deps/datamunge.so' | head -1)"
    if ldd "$so" | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled library still links a datamunge shared library"; fi
    log "bundled library has no datamunge shared library dependency"
  fi
}

registry_check() {
  # The General registry's AutoMerge rules that apply to a package's Project.toml.
  log "Project.toml against General's AutoMerge rules"
  julia --startup-file=no -e '
    import TOML
    p = TOML.parsefile(ARGS[1])
    for key in ("name", "uuid", "version", "authors")
        haskey(p, key) || error("Project.toml lacks $key")
    end
    endswith(p["name"], ".jl") && error("name must not end in .jl")
    occursin(r"^[A-Z][A-Za-z0-9]*$", p["name"]) || error("name must be CamelCase ASCII")
    compat = get(p, "compat", Dict())
    haskey(compat, "julia") || error("[compat] lacks julia")
    for dep in keys(get(p, "deps", Dict()))
        haskey(compat, dep) || error("[compat] lacks $dep")
    end
    println(stderr, p["name"], " ", p["version"], ": compat ", join(sort(collect(keys(compat))), ", "))
  ' "$ROOT/$SUBDIR/Project.toml" || die "Project.toml fails AutoMerge rules"
}
