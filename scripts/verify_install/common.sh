# Shared setup for scripts/verify_install/<lang>.sh (sourced by run.sh; see plans/native-packaging.md).
#
# Each check installs one language binding through its ecosystem's own installer into a scratch
# directory outside the repository and runs a smoke program there. The dev shells point every
# language at the working tree's build/<lang>/prefix (RUBYLIB, PERL5LIB, OCAMLPATH, ...); those
# entries are stripped here so a check cannot pass by finding the CMake-built binding.
#
# Environment:
#   VERIFY_MODE=system   (default) link the installed core found through pkg-config
#   VERIFY_MODE=bundled  build the core from this checkout (DATAMUNGE_USE_SYSTEM_LIB=0); reuses
#                        build/package-core/build through DATAMUNGE_CORE_BUILD_DIR
#   VERIFY_REGISTRY=1    also run the registry's dry-run validation (no publishing)
#   VERIFY_KEEP=1        keep the scratch directory

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
VERIFY_MODE="${VERIFY_MODE:-system}"
VERIFY_REGISTRY="${VERIFY_REGISTRY:-0}"

log() { printf '\033[1m[verify-install %s/%s]\033[0m %s\n' "$VERIFY_LANG" "$VERIFY_MODE" "$*" >&2; }
die() { log "FAIL: $*"; exit 1; }

# Drop every path-list entry that points into the repository (any of the usual separators), and
# unset variables left empty. PWD/OLDPWD and the core's own variables are kept.
strip_repo_paths() {
  local name value kept entry sep
  local root_logical
  root_logical="$(git -C "$ROOT" rev-parse --show-toplevel 2>/dev/null || echo "$ROOT")"
  local names=() kv
  # (env -0, not compgen: the dev shells' bash is the non-interactive build without it)
  while IFS= read -r -d '' kv; do names+=("${kv%%=*}"); done < <(env -0)
  for name in "${names[@]}"; do
    [[ "$name" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    case "$name" in PWD | OLDPWD | DATAMUNGE_PREFIX | PKG_CONFIG_PATH | _ | SHLVL) continue ;; esac
    value="${!name-}"
    [[ "$value" == *"$ROOT"* || "$value" == *"$root_logical"* ]] || continue
    for sep in ':' ';' ' '; do
      kept=""
      IFS="$sep" read -r -a parts <<<"$value"
      for entry in "${parts[@]}"; do
        [[ "$entry" == *"$ROOT"* || "$entry" == *"$root_logical"* ]] && continue
        kept="${kept:+$kept$sep}$entry"
      done
      value="$kept"
    done
    if [[ -z "$value" ]]; then unset "$name"; else export "$name=$value"; fi
  done
  # Binding-specific variables that name a library without a repository path in some setups.
  unset DATAMUNGE_CSHARP_LIBRARY DATAMUNGE_VB_LIBRARY DATAMUNGE_JAVA_LIBRARY DATAMUNGE_PHP_LIBRARY \
    DATAMUNGE_DART_LIBRARY DATAMUNGE_APL_LIBRARY DATAMUNGE_APL_SCRIPT DATAMUNGE_GO_LIB \
    DATAMUNGE_RUST_LIB_DIR DATAMUNGE_FORTRAN_FLAGS GOWORK OCTAVE_SITE_INITFILE 2>/dev/null || true
}

strip_repo_paths
# Packages must build from committed sources, without the generators the dev shells carry.
PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -vE -- '-(rosetta|swig)-[0-9]' | paste -sd:)"
export PATH

SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/datamunge-verify-${VERIFY_LANG}-${VERIFY_MODE}.XXXXXX")"
if [[ "${VERIFY_KEEP:-0}" != 1 ]]; then
  trap 'rm -rf "$SCRATCH"' EXIT
else
  trap 'log "kept $SCRATCH"' EXIT
fi
mkdir -p "$SCRATCH/dist" "$SCRATCH/consumer"

case "$VERIFY_MODE" in
  system)
    export DATAMUNGE_USE_SYSTEM_LIB=1
    pkg-config --exists datamunge || die "no datamunge core on PKG_CONFIG_PATH (system mode)"
    CORE_PREFIX="$(pkg-config --variable=prefix datamunge)"
    CORE_LIBDIR="$(pkg-config --variable=libdir datamunge)"
    log "core: $CORE_PREFIX"
    ;;
  bundled)
    export DATAMUNGE_USE_SYSTEM_LIB=0
    export DATAMUNGE_CORE_BUILD_DIR="${DATAMUNGE_CORE_BUILD_DIR:-$ROOT/build/package-core/build}"
    # Hide the installed core so the package cannot fall back to it.
    if [[ -n "${DATAMUNGE_PREFIX:-}" && -n "${PKG_CONFIG_PATH:-}" ]]; then
      PKG_CONFIG_PATH="$(printf '%s' "$PKG_CONFIG_PATH" | tr ':' '\n' | grep -vF "$DATAMUNGE_PREFIX" | paste -sd: || true)"
      export PKG_CONFIG_PATH
    fi
    unset DATAMUNGE_PREFIX CORE_PREFIX CORE_LIBDIR
    log "core: built from $ROOT (build tree $DATAMUNGE_CORE_BUILD_DIR)"
    ;;
  *) die "unknown VERIFY_MODE=$VERIFY_MODE" ;;
esac

# Expected output of every smoke program: Polynomial([-1, 0, 1]).to_tex("h").
SMOKE_EXPECTED='{h}^{2} - 1'

expect_smoke() { # expect_smoke <output>
  local out="$1"
  if [[ "$out" == *"$SMOKE_EXPECTED"* ]]; then
    log "smoke OK: $SMOKE_EXPECTED"
  else
    printf '%s\n' "$out" >&2
    die "smoke output lacks '$SMOKE_EXPECTED'"
  fi
}

# Default hooks; each <lang>.sh overrides what applies.
supports_bundled() { return 1; }
registry_check() { log "no registry dry run for $VERIFY_LANG"; }
