# Objective-C: stage the GNUstep-make package (scripts/stage_package.py objc), `make && make install` it into
# the USER domain of a scratch HOME (the GNUmakefile runs CMake for the C ABI part first), then build a
# GNUstep-make tool that links -lDM from that domain.
supports_bundled() { return 0; }

stage() {
  [[ -n "${OBJC_STAGED:-}" ]] && return
  OBJC_STAGED="$SCRATCH/staged/datamunge"
  python3 "$ROOT/scripts/stage_package.py" objc "$OBJC_STAGED" >/dev/null
  log "package tree $(du -sh "$OBJC_STAGED" | cut -f1)"
}

verify_install() {
  stage
  [[ "$VERIFY_MODE" == bundled ]] && export DATAMUNGE_USE_SYSTEM_LIB=0 DATAMUNGE_SOURCE_DIR="$ROOT"
  # GNUstep-make uses the compiler it was configured with (clang) only when CC is unset; the shell sets gcc.
  export CC=clang HOME="$SCRATCH/home" GNUSTEP_INSTALLATION_DOMAIN=USER CMAKE_BUILD_PARALLEL_LEVEL="${MAX_JOBS:-12}"
  mkdir -p "$HOME"
  export GNUSTEP_MAKEFILES="$(gnustep-config --variable=GNUSTEP_MAKEFILES)"
  # Nix keeps GNUstep Base's and libobjc2's libraries outside the GNUstep domains (a regular GNUstep
  # install has them in the System domain): name them, with rpaths, for the library and the tool.
  local dir
  GS_LIB_DIRS="" GS_RPATHS=""
  for dir in "${DATAMUNGE_GNUSTEP_BASE_LIB:-}" "${DATAMUNGE_LIBOBJC_ROOT:-}"; do
    [[ -n "$dir" ]] && GS_LIB_DIRS+=" -L$dir/lib" GS_RPATHS+=" -Wl,-rpath,$dir/lib"
  done
  export ADDITIONAL_LIB_DIRS="$GS_LIB_DIRS" ADDITIONAL_LDFLAGS="$GS_RPATHS"
  log "make && make install (GNUstep-make; CMake builds the C ABI part)"
  { make -C "$OBJC_STAGED" messages=yes && make -C "$OBJC_STAGED" install; } >"$SCRATCH/install.log" 2>&1 ||
    { tail -30 "$SCRATCH/install.log" >&2; die "GNUstep-make build/install failed"; }
  local libs headers
  libs="$(gnustep-config --variable=GNUSTEP_USER_LIBRARIES)"; headers="$(gnustep-config --variable=GNUSTEP_USER_HEADERS)"
  [[ -f "$headers/DM/DM.h" ]] || die "DM/DM.h not installed in $headers"
  ls "$libs"/libDM.so* "$libs"/libdatamunge_objc.so >/dev/null || die "libraries not installed in $libs"
  cd "$SCRATCH/consumer"
  cat >main.m <<'OBJC'
#import <DM/DM.h>
#include <stdio.h>
int main(void) {
  @autoreleasepool {
    DMPolynomial *p = [[DMPolynomial alloc] initWithConstant:@[@-1.0, @0.0, @1.0]];
    printf("%s\n", [[p toTex:@"h"] UTF8String]);
  }
  return 0;
}
OBJC
  cat >GNUmakefile <<'MAKE'
include $(GNUSTEP_MAKEFILES)/common.make
TOOL_NAME = consumer
consumer_OBJC_FILES = main.m
consumer_OBJCFLAGS = -fobjc-arc -fblocks
ADDITIONAL_TOOL_LIBS += -lDM
ADDITIONAL_LDFLAGS += -Wl,-rpath,$(GNUSTEP_USER_LIBRARIES)
ADDITIONAL_LIB_DIRS += -L$(GNUSTEP_USER_LIBRARIES)
include $(GNUSTEP_MAKEFILES)/tool.make
MAKE
  make messages=yes >"$SCRATCH/consumer.log" 2>&1 || { tail -30 "$SCRATCH/consumer.log" >&2; die "consumer tool build failed"; }
  expect_smoke "$(./obj/consumer)"
  if [[ "$VERIFY_MODE" == bundled ]]; then
    if ldd "$libs/libdatamunge_objc.so" | grep -Eq 'libdatamunge(_c|_cpp)?\.so'; then die "bundled library still links a datamunge shared library"; fi
    log "bundled C ABI part has no datamunge shared library dependency"
  fi
}

registry_check() {
  stage
  log "no package registry (GNUstep-make installs from the source release); checking the package fields"
  for field in PACKAGE_NAME VERSION LIBRARY_NAME; do
    grep -q "^$field = " "$OBJC_STAGED/GNUmakefile" || die "GNUmakefile sets no $field"
  done
  [[ -f "$OBJC_STAGED/README.md" && -f "$OBJC_STAGED/LICENSE" ]] || die "README.md/LICENSE missing"
}
