#!/usr/bin/env bash
# Usage: scripts/verify_install/run.sh <lang>   (run inside that language's dev shell; see
# `just verify-install-<lang>`). Sources common.sh and <lang>.sh, which defines verify_install
# (package + install + smoke in $SCRATCH) and optionally supports_bundled/registry_check.
set -euo pipefail
VERIFY_LANG="${1:?usage: run.sh <lang>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
[[ -f "$HERE/$VERIFY_LANG.sh" ]] || { echo "no verify script for $VERIFY_LANG" >&2; exit 2; }
# shellcheck source=common.sh
source "$HERE/common.sh"
# shellcheck disable=SC1090
source "$HERE/$VERIFY_LANG.sh"

if [[ "$VERIFY_MODE" == bundled ]] && ! supports_bundled; then
  log "self-contained mode is not supported for $VERIFY_LANG (system core only)"
  exit 0
fi
cd "$SCRATCH"
verify_install
if [[ "$VERIFY_REGISTRY" == 1 ]]; then
  cd "$SCRATCH"
  registry_check
fi
log "PASS"
