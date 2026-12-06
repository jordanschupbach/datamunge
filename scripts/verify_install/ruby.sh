# Ruby: `gem build` the staged gem (scripts/stage_package.py ruby), `gem install` it into a scratch
# GEM_HOME (extconf.rb compiles the extension), require it from outside the repository.
# Self-contained mode builds the core from this checkout (DATAMUNGE_SOURCE_DIR, as a git install would).
supports_bundled() { return 0; }

build_gem() {
  [[ -n "${GEM_FILE:-}" ]] && return
  python3 "$ROOT/scripts/stage_package.py" ruby "$SCRATCH/staged" >/dev/null
  log "gem build"
  (cd "$SCRATCH/staged" && gem build datamunge.gemspec --output "$SCRATCH/dist/datamunge-0.0.1.gem" \
    >"$SCRATCH/gem-build.log" 2>&1) || { cat "$SCRATCH/gem-build.log" >&2; die "gem build failed"; }
  GEM_FILE="$SCRATCH/dist/datamunge-0.0.1.gem"
  log "gem $(basename "$GEM_FILE") ($(du -h "$GEM_FILE" | cut -f1))"
}

verify_install() {
  export GEM_HOME="$SCRATCH/gems" GEM_PATH="$SCRATCH/gems"
  unset RUBYLIB RUBYOPT
  build_gem
  # Self-contained: extconf.rb builds the core from this checkout (a git install finds it itself).
  [[ "$VERIFY_MODE" == bundled ]] && export DATAMUNGE_SOURCE_DIR="$ROOT"
  log "gem install $(basename "$GEM_FILE")"
  MAKEFLAGS="-j${MAX_JOBS:-12}" gem install --local --no-document "$GEM_FILE" >"$SCRATCH/install.log" 2>&1 ||
    { tail -40 "$SCRATCH/install.log" >&2; find "$GEM_HOME" -name mkmf.log -exec tail -30 {} \; >&2; die "gem install failed"; }
  cd "$SCRATCH/consumer"
  expect_smoke "$(ruby -e '
require "datamunge"
p = Datamunge::Polynomial.new([-1.0, 0.0, 1.0])
puts p.to_tex("h")
p = nil
GC.start
')"
  if [[ "$VERIFY_MODE" == bundled ]]; then
    local so
    so="$(find "$GEM_HOME" -name 'datamunge.so' | head -1)"
    if ldd "$so" | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled extension still links a datamunge shared library"; fi
    log "bundled extension has no datamunge shared library dependency"
  fi
}

registry_check() {
  build_gem
  if grep -qi "warning" "$SCRATCH/gem-build.log"; then cat "$SCRATCH/gem-build.log" >&2; die "gem build reported warnings"; fi
  log "gem build clean (no warnings)"
}
