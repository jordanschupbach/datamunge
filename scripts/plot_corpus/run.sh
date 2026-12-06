#!/usr/bin/env bash
# Plot-port differential harness (plans/c-port-plot.md, "Harness").
#
# Builds plot_corpus.cpp against a datamunge build, renders the corpus into OUT_DIR, writes
# OUT_DIR/SHA256SUMS and compares it with a baseline manifest.
#
#   scripts/plot_corpus/run.sh OUT_DIR [BUILD_DIR]
#
#   BUILD_DIR             directory holding libdatamunge_cpp.so (default: build)
#   PLOT_CORPUS_LINK      link inputs to use instead of "-L BUILD_DIR -ldatamunge_cpp -ldatamunge_c" (for example a
#                         list of objects and static archives)
#   PLOT_CORPUS_BASELINE  manifest to compare with (default: scripts/plot_corpus/baseline.sha256;
#                         set it to an empty string to skip the comparison)
#   PLOT_CORPUS_LOCALE    also run under this locale (e.g. de_DE.UTF-8) into OUT_DIR.locale and
#                         require byte-identical output
#   CXX                   C++ compiler (default: g++)
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:?usage: run.sh OUT_DIR [BUILD_DIR]}"
build="$(cd "${2:-$root/build}" && pwd)"
cxx="${CXX:-g++}"
baseline="${PLOT_CORPUS_BASELINE-$here/baseline.sha256}"

mkdir -p "$out"
out="$(cd "$out" && pwd)"
bin="$out.bin"
mkdir -p "$bin"

"$cxx" -std=gnu++23 -O2 -I"$root/include" -c "$here/plot_corpus.cpp" -o "$bin/plot_corpus.o"
if [[ -n "${PLOT_CORPUS_LINK:-}" ]]; then
  # shellcheck disable=SC2086 # word splitting of the link list is intended
  "$cxx" -o "$bin/plot_corpus" "$bin/plot_corpus.o" $PLOT_CORPUS_LINK -lm -pthread -ldl
else
  c_build="$build"
  if [[ -f "$build/c/.native-directory" ]]; then
    c_build="$build/c/$(cat "$build/c/.native-directory")"
  fi
  "$cxx" -o "$bin/plot_corpus" "$bin/plot_corpus.o" -L"$build" -L"$c_build" +    -ldatamunge_cpp -ldatamunge_c -Wl,-rpath,"$build" -Wl,-rpath,"$c_build" -lm -pthread -ldl
fi

manifest() { (cd "$1" && find . -maxdepth 1 -type f ! -name SHA256SUMS -printf '%f\n' | LC_ALL=C sort | xargs sha256sum); }

rm -rf "${out:?}"/*
env -u LD_LIBRARY_PATH "$bin/plot_corpus" "$out"
manifest "$out" > "$out/SHA256SUMS"
echo "manifest: $out/SHA256SUMS ($(wc -l < "$out/SHA256SUMS") files)"

status=0
if [[ -n "${PLOT_CORPUS_LOCALE:-}" ]]; then
  rm -rf "$out.locale"
  env -u LD_LIBRARY_PATH "$bin/plot_corpus" "$out.locale" --locale "$PLOT_CORPUS_LOCALE"
  manifest "$out.locale" > "$out.locale/SHA256SUMS"
  if cmp -s "$out/SHA256SUMS" "$out.locale/SHA256SUMS"; then
    echo "locale $PLOT_CORPUS_LOCALE: identical"
  else
    echo "locale $PLOT_CORPUS_LOCALE: DIFFERS"; diff "$out/SHA256SUMS" "$out.locale/SHA256SUMS" || true; status=1
  fi
fi

if [[ -n "$baseline" && -f "$baseline" ]]; then
  if cmp -s "$baseline" "$out/SHA256SUMS"; then
    echo "baseline: identical ($baseline)"
  else
    echo "baseline: DIFFERS ($baseline)"; diff "$baseline" "$out/SHA256SUMS" || true; status=1
  fi
fi
exit $status
