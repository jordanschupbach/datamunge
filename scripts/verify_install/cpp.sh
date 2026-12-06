# C++ core: consumers outside the tree find the installed library both ways the core ships —
# find_package(datamunge_cpp CONFIG) with the datamunge::datamunge_cpp target, and pkg-config (datamunge_cpp.pc).
# system: the dev shell's core (the Nix package). bundled: the core built and installed from this checkout
# (cmake/BuildBundledCore.cmake, a static, position-independent install), consumed through pkg-config.
supports_bundled() { return 0; }

write_consumer() {
  cat >"$SCRATCH/consumer/main.cpp" <<'CPP'
#include <datamunge/algebra/polynomial.hpp>
#include <datamunge/base/alloc.h>
#include <iostream>
int main() {
  void* memory = datamunge_alloc(8);
  if (!memory) return 1;
  datamunge_free(memory);
  datamunge::algebra::Polynomial p(std::vector<double>{-1.0, 0.0, 1.0});
  std::cout << p.to_tex("h").str() << '\n';
}
CPP
  cat >"$SCRATCH/consumer/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.24)
project(consumer CXX)
set(CMAKE_CXX_STANDARD 23)
find_package(datamunge_cpp CONFIG REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE datamunge::datamunge_cpp)
CMAKE
}

pkg_config_consumer() {
  log "pkg-config consumer ($(pkg-config --modversion datamunge_cpp))"
  c++ -std=c++23 -O1 "$SCRATCH/consumer/main.cpp" -o "$SCRATCH/consumer/pc-consumer" \
    $(pkg-config --cflags --libs datamunge_cpp) -Wl,-rpath,"$(pkg-config --variable=libdir datamunge_cpp)" \
    >"$SCRATCH/pc.log" 2>&1 || { tail -30 "$SCRATCH/pc.log" >&2; die "pkg-config consumer failed to build"; }
  expect_smoke "$("$SCRATCH/consumer/pc-consumer")"
}

verify_install() {
  write_consumer
  if [[ "$VERIFY_MODE" == bundled ]]; then
    log "core from source: cmake/BuildBundledCore.cmake into a scratch prefix"
    cmake -DDATAMUNGE_SOURCE_DIR="$ROOT" -DDATAMUNGE_CORE_PREFIX="$SCRATCH/prefix" -P "$ROOT/cmake/BuildBundledCore.cmake" \
      >"$SCRATCH/core.log" 2>&1 || { tail -30 "$SCRATCH/core.log" >&2; die "core build/install failed"; }
    export PKG_CONFIG_PATH="$SCRATCH/prefix/lib/pkgconfig"
    pkg_config_consumer
    return
  fi
  log "find_package(datamunge_cpp CONFIG) consumer"
  { cmake -S "$SCRATCH/consumer" -B "$SCRATCH/consumer/build" -DCMAKE_BUILD_TYPE=Release &&
    cmake --build "$SCRATCH/consumer/build"; } >"$SCRATCH/cmake.log" 2>&1 || { tail -30 "$SCRATCH/cmake.log" >&2; die "CMake consumer failed"; }
  expect_smoke "$("$SCRATCH/consumer/build/consumer")"
  pkg_config_consumer
}

registry_check() {
  log "no C++ registry here (vcpkg/Conan ports are out of scope); datamunge_cpp.pc and datamunge_cppConfig.cmake are installed"
  pkg-config --exists datamunge_cpp || die "datamunge_cpp.pc not found"
  [[ -n "$(find "$(pkg-config --variable=prefix datamunge_cpp)" -name datamunge_cppConfig.cmake -print -quit)" ]] || die "datamunge_cppConfig.cmake not installed"
}
