# APL (GNU APL): CMake installs the native function library into <prefix>/lib and the workspace script
# datamunge.apl into <prefix>/share/apl; a session loads the script (DATAMUNGE_APL_LIBRARY names the library).
source "$ROOT/scripts/verify_install/cmake_common.sh"
SMOKE_EXPECTED='sum=6'

verify_install() {
  cmake_source_install apl
  cd "$SCRATCH/consumer"
  printf "%s\n" "'sum=',⍕dm∆sum_dvector 1 2 3" ")OFF" >consumer.apl
  expect_smoke "$(DATAMUNGE_APL_LIBRARY="$CMAKE_PREFIX_DIR/lib/libdatamunge_gnu_apl.so" apl --script --noSV --noColor \
    --silent --OFF -f "$CMAKE_PREFIX_DIR/share/apl/datamunge.apl" -f consumer.apl 2>&1)"
  expect_unbundled "$CMAKE_PREFIX_DIR/lib/libdatamunge_gnu_apl.so"
}
