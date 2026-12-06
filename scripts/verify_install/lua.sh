# Lua: archive the staged package (scripts/stage_package.py lua) as the release tarball the rockspec
# names, `luarocks pack` a source rock from a copy of the rockspec pointing at it, `luarocks install`
# that rock into a scratch tree (CMake builds the module), and require it from outside the repository.
supports_bundled() { return 0; }
ROCKSPEC=datamunge-0.0.1-1.rockspec

build_rock() {
  [[ -n "${SRC_ROCK:-}" ]] && return
  python3 "$ROOT/scripts/stage_package.py" lua "$SCRATCH/release/datamunge-lua-0.0.1" >/dev/null
  rm -f "$SCRATCH/release/datamunge-lua-0.0.1/$ROCKSPEC"
  tar -C "$SCRATCH/release" -czf "$SCRATCH/dist/datamunge-lua-0.0.1.tar.gz" datamunge-lua-0.0.1
  log "release tarball datamunge-lua-0.0.1.tar.gz ($(du -h "$SCRATCH/dist/datamunge-lua-0.0.1.tar.gz" | cut -f1))"
  sed "s#url = \"https://github.com/[^\"]*\"#url = \"file://$SCRATCH/dist/datamunge-lua-0.0.1.tar.gz\"#" \
    "$ROOT/src/datamungelua/$ROCKSPEC" >"$SCRATCH/dist/$ROCKSPEC"
  log "luarocks pack $ROCKSPEC"
  (cd "$SCRATCH/dist" && luarocks pack "$ROCKSPEC" >"$SCRATCH/pack.log" 2>&1) || { cat "$SCRATCH/pack.log" >&2; die "luarocks pack failed"; }
  SRC_ROCK="$SCRATCH/dist/datamunge-0.0.1-1.src.rock"
  [[ -f "$SRC_ROCK" ]] || die "no source rock"
}

verify_install() {
  build_rock
  unset LUA_PATH LUA_CPATH LUA_PATH_5_4 LUA_CPATH_5_4
  [[ "$VERIFY_MODE" == bundled ]] && export DATAMUNGE_USE_SYSTEM_LIB=0 DATAMUNGE_SOURCE_DIR="$ROOT"
  log "luarocks install $(basename "$SRC_ROCK")"
  (cd "$SCRATCH/dist" && CMAKE_BUILD_PARALLEL_LEVEL="${MAX_JOBS:-12}" luarocks --tree "$SCRATCH/rocks" install "$SRC_ROCK") \
    >"$SCRATCH/install.log" 2>&1 || { tail -40 "$SCRATCH/install.log" >&2; die "luarocks install failed"; }
  cd "$SCRATCH/consumer"
  expect_smoke "$(eval "$(luarocks --tree "$SCRATCH/rocks" path)" && lua -e '
local dm = require("datamunge")
local p = dm.Polynomial({-1, 0, 1})
print(p:to_tex("h"))
p = nil
collectgarbage()
')"
  if [[ "$VERIFY_MODE" == bundled ]]; then
    local so
    so="$(find "$SCRATCH/rocks/lib/lua" -name 'datamunge.so' | head -1)"
    if ldd "$so" | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled module still links a datamunge shared library"; fi
    log "bundled module has no datamunge shared library dependency"
  fi
}

registry_check() {
  log "luarocks lint $ROCKSPEC"
  luarocks lint "$ROOT/src/datamungelua/$ROCKSPEC" >&2 || die "luarocks lint failed"
  build_rock
  log "rockspec lints; source rock $(basename "$SRC_ROCK") ($(du -h "$SRC_ROCK" | cut -f1)) packs"
}
