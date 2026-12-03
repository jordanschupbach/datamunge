# Python: build the sdist, `pip install` it into a fresh venv, import it from outside the repo.
# Self-contained mode is setup.py's default (the core compiled into the extension).
supports_bundled() { return 0; }

verify_install() {
  log "building sdist"
  (cd "$ROOT" && python -m build --sdist --outdir "$SCRATCH/dist" >"$SCRATCH/sdist.log" 2>&1) ||
    { tail -40 "$SCRATCH/sdist.log" >&2; die "sdist build failed"; }
  local sdist
  sdist="$(ls "$SCRATCH"/dist/*.tar.gz)"
  python -m venv "$SCRATCH/venv"
  log "pip install $(basename "$sdist")"
  # setup.py's DATAMUNGE_USE_SYSTEM_LIB is 1 (system) or unset (self-contained default).
  if [[ "$VERIFY_MODE" == bundled ]]; then unset DATAMUNGE_USE_SYSTEM_LIB; fi
  MAX_JOBS="${MAX_JOBS:-12}" "$SCRATCH/venv/bin/pip" install --no-cache-dir "$sdist" >"$SCRATCH/install.log" 2>&1 ||
    { tail -60 "$SCRATCH/install.log" >&2; die "pip install failed"; }
  cd "$SCRATCH/consumer"
  expect_smoke "$(env -u PYTHONPATH PYTHONNOUSERSITE=1 "$SCRATCH/venv/bin/python" -c '
from pydatamunge import datamunge as dm
p = dm.Polynomial([-1, 0, 1])
print(p.to_tex("h"))
del p
')"
}

registry_check() {
  log "twine check"
  (cd "$ROOT" && python -m build --wheel --outdir "$SCRATCH/dist" >"$SCRATCH/wheel.log" 2>&1) ||
    { tail -40 "$SCRATCH/wheel.log" >&2; die "wheel build failed"; }
  python -m twine check --strict "$SCRATCH"/dist/* || die "twine check failed"
}
