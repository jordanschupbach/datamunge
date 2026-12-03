# Tcl: CMake installs the package (datamunge.tcl, pkgIndex.tcl and the extension) into <prefix>/lib/datamunge,
# a directory `package require` finds through auto_path (TCLLIBPATH).
source "$ROOT/scripts/verify_install/cmake_common.sh"
SMOKE_EXPECTED='sum=6.0'

verify_install() {
  cmake_source_install tcl
  [[ -f "$CMAKE_PREFIX_DIR/lib/datamunge/pkgIndex.tcl" ]] || die "pkgIndex.tcl not installed"
  expect_smoke "$(echo 'package require datamunge; puts "sum=[datamunge::sum_dvector {1.0 2.0 3.0}]"' |
    TCLLIBPATH="$CMAKE_PREFIX_DIR/lib" tclsh 2>&1)"
  expect_unbundled "$(ls "$CMAKE_PREFIX_DIR"/lib/datamunge/*.so | head -1)"
}
