# PHP: `composer archive` the staged package (scripts/stage_package.py php; the split repository
# Packagist reads), require it from a fresh consumer through an artifact repository (the dist zip
# Packagist would serve), run vendor/bin/datamunge-build-native, and use it from outside the repo.
supports_bundled() { return 0; }

archive() {
  [[ -n "${PHP_ZIP:-}" ]] && return
  python3 "$ROOT/scripts/stage_package.py" php "$SCRATCH/staged" >/dev/null
  # Packagist takes the version from the git tag; an artifact repository reads it from composer.json.
  python3 - "$SCRATCH/staged/composer.json" <<'PY'
import json, sys
path = sys.argv[1]
data = json.load(open(path))
data["version"] = "0.0.1"
json.dump(data, open(path, "w"), indent=4)
PY
  log "composer archive (staged package, version 0.0.1 as the v0.0.1 tag gives it)"
  (cd "$SCRATCH/staged" && composer archive --format=zip --dir="$SCRATCH/dist" --file=datamunge-0.0.1 \
    >"$SCRATCH/archive.log" 2>&1) || { cat "$SCRATCH/archive.log" >&2; die "composer archive failed"; }
  PHP_ZIP="$SCRATCH/dist/datamunge-0.0.1.zip"
  log "dist $(basename "$PHP_ZIP") ($(du -h "$PHP_ZIP" | cut -f1))"
}

verify_install() {
  archive
  unset DATAMUNGE_PHP_LIBRARY
  export COMPOSER_HOME="$SCRATCH/composer-home" COMPOSER_CACHE_DIR="$SCRATCH/composer-cache"
  [[ "$VERIFY_MODE" == bundled ]] && export DATAMUNGE_USE_SYSTEM_LIB=0 DATAMUNGE_SOURCE_DIR="$ROOT"
  cd "$SCRATCH/consumer"
  cat >composer.json <<JSON
{
    "name": "example/consumer",
    "repositories": [{"type": "artifact", "url": "$SCRATCH/dist"}, {"packagist.org": false}],
    "require": {"jordanschupbach/datamunge": "0.0.1"}
}
JSON
  log "composer install"
  composer install --no-interaction --no-progress >"$SCRATCH/install.log" 2>&1 || { cat "$SCRATCH/install.log" >&2; die "composer install failed"; }
  log "vendor/bin/datamunge-build-native"
  CMAKE_BUILD_PARALLEL_LEVEL="${MAX_JOBS:-12}" vendor/bin/datamunge-build-native >"$SCRATCH/build.log" 2>&1 ||
    { tail -40 "$SCRATCH/build.log" >&2; die "datamunge-build-native failed"; }
  expect_smoke "$(php -d ffi.enable=1 -r '
require "vendor/autoload.php";
$p = new Datamunge\Polynomial([-1.0, 0.0, 1.0]);
echo $p->toTex("h"), "\n";
unset($p);
')"
  if [[ "$VERIFY_MODE" == bundled ]]; then
    local so
    so="$(find vendor/jordanschupbach/datamunge/php/lib -name 'libdatamunge_php.*' | head -1)"
    if ldd "$so" | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled library still links a datamunge shared library"; fi
    log "bundled library has no datamunge shared library dependency"
  fi
}

registry_check() {
  archive
  log "composer validate --strict"
  (cd "$ROOT/src/datamungephp" && composer validate --strict --no-check-lock) >&2 || die "composer validate failed"
}
