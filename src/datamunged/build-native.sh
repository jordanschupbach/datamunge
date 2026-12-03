#!/bin/sh
# dub preGenerateCommands (dub.json): builds lib/libdatamunge_wrap.so (.dylib), the SWIG wrapper library
# the generated module dlopens, from source/datamunged_wrap.cpp. It links the installed datamunge C++
# library (pkg-config datamunge) unless DATAMUNGE_USE_SYSTEM_LIB=0, which builds the library from the
# datamunge checkout in DATAMUNGE_SOURCE_DIR (cmake/BuildBundledCore.cmake) and links it statically.
# dub.json gives programs an rpath to lib/. Skipped while the library is newer than the wrapper.
set -eu
cd "${DUB_PACKAGE_DIR:-$(dirname "$0")}"
ext=so
[ "$(uname -s)" = Darwin ] && ext=dylib
out="lib/libdatamunge_wrap.$ext"
mode="${DATAMUNGE_USE_SYSTEM_LIB:-1}"
if [ -f "$out" ] && [ "$out" -nt source/datamunged_wrap.cpp ] && [ "$(cat lib/.mode 2>/dev/null)" = "$mode" ]; then
  exit 0
fi
mkdir -p lib
if [ "$mode" = 0 ]; then
  : "${DATAMUNGE_SOURCE_DIR:?datamunged: DATAMUNGE_USE_SYSTEM_LIB=0 needs DATAMUNGE_SOURCE_DIR (a datamunge checkout)}"
  prefix="$PWD/lib/datamunge-core"
  cmake "-DDATAMUNGE_SOURCE_DIR=$DATAMUNGE_SOURCE_DIR" "-DDATAMUNGE_CORE_PREFIX=$prefix" \
    -P "$DATAMUNGE_SOURCE_DIR/cmake/BuildBundledCore.cmake" >&2
  PKG_CONFIG_PATH="$prefix/lib/pkgconfig"
  export PKG_CONFIG_PATH
  libs="$(pkg-config --static --libs datamunge)"
  rpath=""
else
  pkg-config --exists datamunge || {
    echo "datamunged: pkg-config cannot find datamunge (datamunge.pc on PKG_CONFIG_PATH)" >&2
    exit 1
  }
  libs="$(pkg-config --libs datamunge)"
  rpath="-Wl,-rpath,$(pkg-config --variable=libdir datamunge)"
fi
echo "datamunged: building $out" >&2
# shellcheck disable=SC2046,SC2086
"${CXX:-c++}" -std=c++23 -shared -fPIC -O1 $(pkg-config --cflags datamunge) -o "$out" \
  source/datamunged_wrap.cpp $libs $rpath
echo "$mode" >lib/.mode
