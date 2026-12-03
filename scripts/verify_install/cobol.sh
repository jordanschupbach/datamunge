# COBOL (GnuCOBOL): CMake installs libdatamungecobol into <prefix>/lib and the copybooks into
# <prefix>/share/cobol/copy; a program COPYs datamunge.cpy and links -ldatamungecobol.
source "$ROOT/scripts/verify_install/cmake_common.sh"
SMOKE_EXPECTED='sum=6'

verify_install() {
  cmake_source_install cobol
  cd "$SCRATCH/consumer"
  cat >consumer.cob <<'COB'
IDENTIFICATION DIVISION.
PROGRAM-ID. CONSUMER.
DATA DIVISION.
WORKING-STORAGE SECTION.
COPY "datamunge.cpy".
PROCEDURE DIVISION.
    MOVE 1.0 TO DM-MAKE-DVECTOR-A
    MOVE 2.0 TO DM-MAKE-DVECTOR-B
    MOVE 3.0 TO DM-MAKE-DVECTOR-C
    CALL "dm_make_dvector" USING DM-MAKE-DVECTOR DM-STATUS
    MOVE DM-MAKE-DVECTOR-RESULT TO DM-SUM-DVECTOR-VALUES
    CALL "dm_sum_dvector" USING DM-SUM-DVECTOR DM-STATUS
    IF DM-SUM-DVECTOR-RESULT = 6.0
        DISPLAY "sum=6"
    END-IF
    STOP RUN.
COB
  cobc -x -free -fstatic-call -I "$CMAKE_PREFIX_DIR/share/cobol/copy" -L "$CMAKE_PREFIX_DIR/lib" -ldatamungecobol \
    -Q -Wl,-rpath,"$CMAKE_PREFIX_DIR/lib" -o consumer consumer.cob >"$SCRATCH/consumer.log" 2>&1 ||
    { cat "$SCRATCH/consumer.log" >&2; die "cobc failed"; }
  expect_smoke "$(./consumer)"
  expect_unbundled "$CMAKE_PREFIX_DIR/lib/libdatamungecobol.so"
}
