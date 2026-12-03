# JavaScript: `npm pack` the package, `npm install` the tarball into a fresh consumer project (its
# install script runs node-gyp against the static binding.gyp), require it from there.
# Self-contained mode is setup.js' default (the core sources compile into the addon).
supports_bundled() { return 0; }

pack() {
  [[ -n "${NPM_TARBALL:-}" ]] && return
  log "npm pack"
  (cd "$ROOT" && npm pack --silent --pack-destination "$SCRATCH/dist" >"$SCRATCH/pack.log" 2>&1) ||
    { tail -30 "$SCRATCH/pack.log" >&2; die "npm pack failed"; }
  NPM_TARBALL="$(ls "$SCRATCH"/dist/*.tgz)"
  log "tarball $(basename "$NPM_TARBALL") ($(du -h "$NPM_TARBALL" | cut -f1))"
}

verify_install() {
  pack
  if [[ "$VERIFY_MODE" == bundled ]]; then unset DATAMUNGE_USE_SYSTEM_LIB; fi
  cd "$SCRATCH/consumer"
  npm init -y >/dev/null
  log "npm install $(basename "$NPM_TARBALL")"
  # npm's bundled node-gyp needs Node's headers; the nix nodejs ships them.
  export npm_config_nodedir="${npm_config_nodedir:-$(dirname "$(dirname "$(command -v node)")")}"
  JOBS=max npm install --no-audit --no-fund --foreground-scripts "$NPM_TARBALL" >"$SCRATCH/install.log" 2>&1 ||
    { tail -60 "$SCRATCH/install.log" >&2; die "npm install failed"; }
  expect_smoke "$(env -u NODE_PATH node -e '
const dm = require("@datamunge/datamungejs");
let p = new dm.Polynomial([-1, 0, 1]);
console.log(p.to_tex("h"));
p = null;
')"
}

registry_check() {
  pack
  log "npm publish --dry-run"
  (cd "$ROOT" && npm publish --dry-run --access public --ignore-scripts >"$SCRATCH/publish.log" 2>&1) ||
    { tail -30 "$SCRATCH/publish.log" >&2; die "npm publish --dry-run failed"; }
  grep -E "total files|package size|unpacked size" "$SCRATCH/publish.log" >&2 || true
}
