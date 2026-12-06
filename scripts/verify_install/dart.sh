# Dart: stage the pub package (scripts/stage_package.py dart; what `dart pub publish` uploads), then
# `dart run` a fresh consumer depending on it: pub resolves the hook's dependencies (code_assets, hooks,
# native_toolchain_c) from pub.dev, and the build hook compiles the C++ part into the code asset the
# package loads. The registry check is `dart pub publish --dry-run`.
supports_bundled() { return 0; }

stage() {
  [[ -n "${DART_STAGED:-}" ]] && return
  python3 "$ROOT/scripts/stage_package.py" dart "$SCRATCH/staged/datamunge" >/dev/null
  DART_STAGED="$SCRATCH/staged/datamunge"
  log "staged package $(du -sh "$DART_STAGED" | cut -f1)"
}

dart_env() {
  export PUB_CACHE="${PUB_CACHE_DIR:-$ROOT/build/pub-cache}" HOME="$SCRATCH/home"
  mkdir -p "$PUB_CACHE" "$HOME"
  unset DATAMUNGE_DART_LIBRARY
}

verify_install() {
  dart_env
  stage
  # Hooks see a filtered environment: the application passes the core's location as user-defines.
  local defines="      pkg_config_path: \"$PKG_CONFIG_PATH\""
  [[ "$VERIFY_MODE" == bundled ]] && defines="      use_system_lib: false
      source_dir: \"$ROOT\""
  cd "$SCRATCH/consumer"
  mkdir -p bin
  cat >pubspec.yaml <<YAML
name: consumer
environment:
  sdk: ^3.10.0
dependencies:
  datamunge:
    path: $DART_STAGED
hooks:
  user_defines:
    datamunge:
$defines
YAML
  cat >bin/consumer.dart <<'DART'
import 'package:datamunge/datamunge.dart';

void main() {
  final p = Polynomial([-1.0, 0.0, 1.0]);
  print(p.toTex('h'));
}
DART
  log "dart pub get && dart run (the build hook compiles the code asset)"
  dart pub get >"$SCRATCH/pubget.log" 2>&1 || { cat "$SCRATCH/pubget.log" >&2; die "dart pub get failed"; }
  local out
  out="$(dart run bin/consumer.dart 2>"$SCRATCH/run.log")" || { tail -40 "$SCRATCH/run.log" >&2; die "dart run failed"; }
  expect_smoke "$out"
  if [[ "$VERIFY_MODE" == bundled ]]; then
    local so
    so="$(find "$SCRATCH/consumer/.dart_tool" -name 'libdatamunge_dart.so' | head -1)"
    [[ -n "$so" ]] || die "no code asset libdatamunge_dart.so"
    if ldd "$so" | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled code asset still links a datamunge shared library"; fi
    log "bundled code asset has no datamunge shared library dependency"
  fi
}

registry_check() {
  dart_env
  stage
  log "dart pub publish --dry-run"
  (cd "$DART_STAGED" && dart pub publish --dry-run >"$SCRATCH/publish.log" 2>&1) || { cat "$SCRATCH/publish.log" >&2; die "pub publish --dry-run failed"; }
  tail -3 "$SCRATCH/publish.log" >&2
}
