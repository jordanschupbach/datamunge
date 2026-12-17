#!/usr/bin/env bash
# Line coverage reports for the native libraries.
#
# Usage: scripts/coverage.sh c|cpp|full [jobs]
#        scripts/coverage.sh view
#
#   c     the C tests (tests/c, CTest label `c`) over the C sources (.c/.h)
#   cpp   the C++ test suites over the C++ sources (.cpp/.hpp)
#   full  every test over every library source
#   view  open build/coverage/index.html, which links whichever reports are built
#
# Each report lands in build/coverage/<mode>/html. The three share one instrumented build
# tree (build/coverage/tests), kept between runs, so a run only recompiles what changed;
# the counters (.gcda) are cleared instead of the tree. CTest keeps its timing data there
# too and starts the slowest tests first. Set DATAMUNGE_COVERAGE_CLEAN=1 to start from an
# empty tree.
#
# GoogleTest runners run in shards of ~32 cases per process rather than one process per
# case (see datamunge_gtest_discover_tests in tests/CMakeLists.txt), so a failure is
# reported against its shard; the shard's output names the failing cases. Set
# DATAMUNGE_COVERAGE_GTEST_SHARD_SIZE to change the size, or to 0 for one test per case.
#
# Coverage builds at -O0; the Nix cc-wrapper's fortify hardening forces
# -D_FORTIFY_SOURCE, which glibc rejects without optimization (fatal under
# -Werror), so fortify is dropped from NIX_HARDENING_ENABLE for this build only.
# C and C++ are both built with GCC so every .gcda file matches gcov (the dev
# shell's CC is clang); TinyCC has no coverage instrumentation. Test failures do
# not block the report; the script still exits with CTest's status afterwards.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root="$PWD"

mode="${1:-}"
out=build/coverage
tree="$out/tests"

# ---- index page: one entry per report, built or not ----
write_index() {
  mkdir -p "$out"
  {
    cat <<'EOF'
<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Coverage</title>
<style>
  body { font: 15px/1.5 system-ui, sans-serif; max-width: 46rem; margin: 3rem auto; padding: 0 1rem; color: #1f2328; }
  h1 { font-size: 1.4rem; margin-bottom: 1.5rem; }
  table { border-collapse: collapse; width: 100%; }
  th, td { text-align: left; padding: .55rem .75rem; border-bottom: 1px solid #d8dee4; }
  th { font-weight: 600; color: #59636e; font-size: .85rem; }
  td.num { font-variant-numeric: tabular-nums; }
  .missing { color: #59636e; }
  code { font-size: .9em; background: #f0f2f4; padding: .1rem .3rem; border-radius: 4px; }
  @media (prefers-color-scheme: dark) {
    body { background: #0d1117; color: #e6edf3; } th, .missing { color: #9198a1; }
    th, td { border-color: #30363d; } code { background: #1f242b; } a { color: #4493f8; }
  }
</style></head><body>
<h1>Coverage reports</h1>
<table><thead><tr><th>Report</th><th>Lines</th><th>Coverage</th><th>Built</th><th>Tests</th></tr></thead><tbody>
EOF
    for entry in "c|C (tests/c over .c/.h)|just coverage" \
                 "cpp|C++ (C++ suites over .cpp/.hpp)|just coverage-cpp" \
                 "full|Full (every test, every source)|just coverage-full"; do
      IFS='|' read -r key label command <<<"$entry"
      info="$out/$key/coverage.info"
      if [ -f "$out/$key/html/index.html" ] && [ -f "$info" ]; then
        read -r hit found < <(awk -F: '/^LH:/{h+=$2} /^LF:/{f+=$2} END{print h+0, f+0}' "$info")
        percent="$(awk -v h="$hit" -v f="$found" 'BEGIN{ if (f) printf "%.1f%%", 100*h/f; else print "-" }')"
        built="$(date -r "$out/$key/html/index.html" '+%Y-%m-%d %H:%M')"
        status="$(cat "$out/$key/ctest-status" 2>/dev/null || echo '?')"
        if [ "$status" = 0 ]; then tests="passed"; else tests="failures (exit $status)"; fi
        echo "<tr><td><a href=\"$key/html/index.html\">$label</a></td><td class=\"num\">$hit / $found</td><td class=\"num\">$percent</td><td>$built</td><td>$tests</td></tr>"
      else
        echo "<tr class=\"missing\"><td>$label</td><td colspan=\"4\">not built: run <code>$command</code></td></tr>"
      fi
    done
    echo "</tbody></table></body></html>"
  } > "$out/index.html"
}

open_in_browser() {
  local page="$root/$out/index.html"
  if [ -n "${BROWSER:-}" ]; then "$BROWSER" "$page" >/dev/null 2>&1 &
  elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$page" >/dev/null 2>&1 &
  elif command -v open >/dev/null 2>&1; then open "$page"
  else echo "coverage: open $page in a browser"; return
  fi
  echo "coverage: opened $page"
}

case "$mode" in
  view) write_index; open_in_browser; exit 0 ;;
  c|cpp|full) ;;
  *) echo "usage: $0 c|cpp|full [jobs] | view" >&2; exit 2 ;;
esac
jobs="${2:-$(getconf _NPROCESSORS_ONLN)}"
report="$out/$mode"

if [ -n "${NIX_HARDENING_ENABLE:-}" ]; then
  NIX_HARDENING_ENABLE="$(printf "%s\n" $NIX_HARDENING_ENABLE | grep -vxE "fortify3?" | tr "\n" " ")"
  export NIX_HARDENING_ENABLE
fi

generator="Unix Makefiles"
make_program="$(command -v make)"
if command -v ninja >/dev/null 2>&1; then
  generator="Ninja"
  make_program="$(command -v ninja)"
fi
# A tree configured for another generator (or a requested clean) starts over. Reports
# written by an older version of this script sat directly in build/coverage.
if [ "${DATAMUNGE_COVERAGE_CLEAN:-0}" = 1 ] ||
   { [ -f "$tree/CMakeCache.txt" ] && ! grep -qx "CMAKE_GENERATOR:INTERNAL=$generator" "$tree/CMakeCache.txt"; }; then
  rm -rf "$tree"
fi
rm -rf "$report" "$out/html" "$out/coverage.info" "$out/ctest-status"
mkdir -p "$report"

configure=(-DCMAKE_BUILD_TYPE=Debug -DENABLE_TEST_COVERAGE=ON
  -DCMAKE_C_COMPILER="$(command -v gcc)" -DCMAKE_CXX_COMPILER="$(command -v g++)"
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_MAKE_PROGRAM="$make_program")
if [ -n "${DATAMUNGE_COVERAGE_GTEST_SHARD_SIZE:-}" ]; then
  configure+=(-DDATAMUNGE_COVERAGE_GTEST_SHARD_SIZE="$DATAMUNGE_COVERAGE_GTEST_SHARD_SIZE")
fi
for p in /nix/store/*-gtest-*-dev; do
  if [ -f "$p/lib/cmake/GTest/GTestConfig.cmake" ]; then
    configure+=(-DCMAKE_PREFIX_PATH="$p")
    break
  fi
done
# Reuse object files across clean trees and branch switches. Instrumented objects
# get their own cache (outside the tree, so a clean run keeps it) rather than evicting
# the regular build's. The Nix wrapper adds flags ccache cannot see, so its
# environment selects a separate cache namespace.
if command -v ccache >/dev/null 2>&1; then
  configure+=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
  export CCACHE_DIR="${DATAMUNGE_COVERAGE_CCACHE_DIR:-$root/build/ccache-coverage}"
  export CCACHE_MAXSIZE="${CCACHE_MAXSIZE:-4G}"
  CCACHE_NAMESPACE="coverage-$(printf "%s\n" "${NIX_CC:-}" "${NIX_CFLAGS_COMPILE:-}" "${NIX_LDFLAGS:-}" \
    "${NIX_HARDENING_ENABLE:-}" "${NIX_BINTOOLS:-}" | sha256sum | cut -c1-16)"
  export CCACHE_NAMESPACE
else
  configure+=(-UCMAKE_C_COMPILER_LAUNCHER -UCMAKE_CXX_COMPILER_LAUNCHER)
fi
# The instrumented test runners are large; mold links them many times faster.
if command -v ld.mold >/dev/null 2>&1; then
  configure+=(-DCMAKE_LINKER_TYPE=MOLD)
else
  configure+=(-UCMAKE_LINKER_TYPE)
fi

cmake -S tests -B "$tree" -G "$generator" "${configure[@]}"

build_targets=()
ctest_select=()
case "$mode" in
  c)   build_targets=(--target c_tests); ctest_select=(-L '^c$') ;;
  cpp) ctest_select=(-LE '^c$') ;;
esac
cmake --build "$tree" --parallel "$jobs" "${build_targets[@]}"

# Counters from a previous run (of any mode, or of a source that has since changed)
# would be merged into this one, so every run starts from zero.
find "$tree" -name '*.gcda' -delete

ctest_status=0
ctest --test-dir "$tree" --output-on-failure --parallel "$jobs" "${ctest_select[@]}" || ctest_status=$?
echo "$ctest_status" > "$report/ctest-status"

lcov -c --parallel "$jobs" --rc lcov_function_coverage=0 \
  --ignore-errors mismatch,inconsistent,negative \
  --directory "$tree" --output-file "$report/coverage.info"
# Keep the library sources of the report's language. The C++ suites also run the C core
# underneath, and C headers are shared, so the language is told by file extension.
case "$mode" in
  c)   keep=("$root/src/*.c" "$root/src/*.h" "$root/src/*.inc" "$root/include/*.h") ;;
  cpp) keep=("$root/src/*.cpp" "$root/src/*.hpp" "$root/src/*.inc" "$root/include/*.hpp") ;;
  full) keep=() ;;
esac
if [ "${#keep[@]}" -gt 0 ]; then
  lcov --ignore-errors inconsistent --ignore-errors unused \
    --extract "$report/coverage.info" "${keep[@]}" --output-file "$report/coverage.info"
else
  lcov --ignore-errors inconsistent --ignore-errors unused \
    -r "$report/coverage.info" '/nix/store/*' '*/_deps/*' --output-file "$report/coverage.info"
fi
genhtml --rc genhtml_function_coverage=0 --ignore-errors inconsistent --ignore-errors corrupt \
  "$report/coverage.info" --output-directory "$report/html"
write_index

if [ "$ctest_status" != 0 ]; then
  echo "coverage: report written to $report/html, but ctest failed (exit $ctest_status)" >&2
  exit "$ctest_status"
fi
echo "coverage: report written to $report/html (just view-coverage)"
