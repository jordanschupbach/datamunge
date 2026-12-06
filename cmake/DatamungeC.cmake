if(CMAKE_C_COMPILER_ID STREQUAL "TinyCC")
  # CMake does not supply TinyCC's dependency flags for Ninja.
  set(CMAKE_DEPFILE_FLAGS_C "-MD -MF <DEP_FILE>")
endif()

set(c_source_root "${PROJECT_SOURCE_DIR}/src/datamunge")
option(DATAMUNGE_C_TRACK_SOURCE_DIRECTORIES
  "Use Ninja directory timestamps to detect added and removed C sources" OFF)
if(DATAMUNGE_C_TRACK_SOURCE_DIRECTORIES AND CMAKE_GENERATOR STREQUAL "Ninja"
   AND CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux")
  # An atomic save changes a directory timestamp. Rescan in Ninja and
  # rerun CMake only if the sorted source list actually changes.
  set(c_source_list "${CMAKE_CURRENT_BINARY_DIR}/datamunge-c-sources.txt")
  set(c_source_scanner "${CMAKE_CURRENT_LIST_DIR}/DatamungeScanC.cmake")
  set(c_scan_command "${CMAKE_COMMAND}" "-Dsource_root=${c_source_root}"
    "-Dsource_list=${c_source_list}" -P "${c_source_scanner}")
  execute_process(COMMAND ${c_scan_command} COMMAND_ERROR_IS_FATAL ANY)
  file(STRINGS "${c_source_list}" c_sources)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${c_source_list}")
  add_custom_command(OUTPUT "${c_source_list}" COMMAND ${c_scan_command}
    DEPENDS "${c_source_scanner}" DEPFILE "${c_source_list}.d" VERBATIM)
  add_custom_target(datamunge-scan-c-sources DEPENDS "${c_source_list}")
else()
  file(GLOB_RECURSE c_sources CONFIGURE_DEPENDS "${c_source_root}/*.c")
endif()
if(NOT WIN32 OR NOT CMAKE_C_COMPILER_ID STREQUAL "TinyCC")
  list(FILTER c_sources EXCLUDE REGEX "/tinycc_runtime[.]c$")
endif()
add_library(datamunge_c ${datamunge_library_type} ${c_sources})
# Preserve individually rounded operations in the CAD transforms, math, and exact predicates.
set_property(SOURCE "${c_source_root}/cad/blend_scene.c" "${c_source_root}/cad/math.c"
  "${c_source_root}/cad/curve.c" "${c_source_root}/cad/nurbs.c" "${c_source_root}/cad/predicates.c" APPEND PROPERTY COMPILE_OPTIONS
  "$<$<COMPILE_LANG_AND_ID:C,GNU,Clang,AppleClang>:-ffp-contract=off>;$<$<COMPILE_LANG_AND_ID:C,MSVC>:/fp:strict>")
if(DATAMUNGE_X11_LIBRARY)
  set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/plot/detail/xlib.c" APPEND PROPERTY COMPILE_DEFINITIONS
    "DATAMUNGE_X11_LIBRARY=\"${DATAMUNGE_X11_LIBRARY}\"")
endif()
set_target_properties(datamunge_c PROPERTIES C_STANDARD 17 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF
                                             LINKER_LANGUAGE C POSITION_INDEPENDENT_CODE ON)
target_include_directories(datamunge_c PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${datamunge_install_include}>")
target_compile_definitions(datamunge_c PRIVATE DATAMUNGE_C_BUILDING=1)
option(DATAMUNGE_FORCE_SOFTWARE_ATOMICS "Use serialized private atomics (TinyCC/GCC/Clang)" OFF)
if(DATAMUNGE_FORCE_SOFTWARE_ATOMICS)
  if(MSVC)
    message(FATAL_ERROR "Software atomics require TinyCC, GCC or Clang; MSVC uses native C11 atomics")
  endif()
  target_compile_definitions(datamunge_c PRIVATE DATAMUNGE_FORCE_SOFTWARE_ATOMICS=1)
endif()
if(WIN32 AND CMAKE_C_COMPILER_ID STREQUAL "TinyCC")
  target_compile_options(datamunge_c PRIVATE
    -include "${c_source_root}/base/platform/tinycc_runtime.h")
  target_link_libraries(datamunge_c PRIVATE -lucrtbase)
  # TinyCC emits no MSVC .lib; publish its actual import-definition format.
  set_target_properties(datamunge_c PROPERTIES IMPORT_SUFFIX ".def")
  add_custom_command(TARGET datamunge_c POST_BUILD
    COMMAND "${CMAKE_C_COMPILER}" -impdef "$<TARGET_FILE:datamunge_c>"
      -o "$<TARGET_LINKER_FILE:datamunge_c>" VERBATIM)
endif()
if(MSVC)
  # Use the portable C library API; the _s alternatives are Microsoft-specific.
  target_compile_definitions(datamunge_c PRIVATE _CRT_SECURE_NO_WARNINGS)
  # Cache-line padding in the worker team is intentional.
  target_compile_options(datamunge_c PRIVATE /wd4324)
  # Preserve ordered min/max tie selection, including the sign of zero.
  set_property(SOURCE "${c_source_root}/nn/elementwise.c" APPEND PROPERTY COMPILE_OPTIONS /fp:strict)
endif()
option(DATAMUNGE_FORCE_SOFTWARE_INT128 "Use two-word 128-bit integer arithmetic even with a native type" OFF)
include(CheckCSourceCompiles)
check_c_source_compiles([=[
#if !defined(__SIZEOF_INT128__)
#error No native 128-bit integer
#endif
__extension__ typedef unsigned __int128 uint128;
int main(void) { return sizeof(uint128) != 16; }
]=] DATAMUNGE_C_HAS_NATIVE_INT128)
if(DATAMUNGE_FORCE_SOFTWARE_INT128 OR NOT DATAMUNGE_C_HAS_NATIVE_INT128)
  # Public wide values are passed by value and embedded in traces. Consumers must
  # use the representation chosen by this build, even with a different compiler.
  target_compile_definitions(datamunge_c PUBLIC DATAMUNGE_SOFTWARE_INT128=1)
  set(datamunge_c_pkg_config_flags "-DDATAMUNGE_SOFTWARE_INT128=1")
endif()

option(DATAMUNGE_FORCE_SOFTWARE_COMPLEX "Use real/imaginary pairs even with native C complex arithmetic" OFF)
check_c_source_compiles([=[
#include <complex.h>
static double _Complex z;
static long double _Complex w;
int main(void) {
  z = CMPLX(1., 2.);
  w = CMPLXL(1.L, 2.L);
  return creal(z) != creall(w);
}
]=] DATAMUNGE_C_HAS_NATIVE_COMPLEX)
if(DATAMUNGE_FORCE_SOFTWARE_COMPLEX OR NOT DATAMUNGE_C_HAS_NATIVE_COMPLEX)
  target_compile_definitions(datamunge_c PRIVATE DATAMUNGE_SOFTWARE_COMPLEX=1)
endif()

option(DATAMUNGE_FORCE_SOFTWARE_THREAD_LOCAL "Use OS keys even with native thread-local storage" OFF)
check_c_source_compiles([=[
#if defined(_MSC_VER)
static __declspec(thread) int local;
#else
static _Thread_local int local;
#endif
int main(void) { return ++local - 1; }
]=] DATAMUNGE_C_HAS_NATIVE_THREAD_LOCAL)
if(DATAMUNGE_FORCE_SOFTWARE_THREAD_LOCAL OR NOT DATAMUNGE_C_HAS_NATIVE_THREAD_LOCAL)
  target_compile_definitions(datamunge_c PRIVATE DATAMUNGE_SOFTWARE_THREAD_LOCAL=1)
endif()
target_compile_options(datamunge_c PRIVATE
  "$<$<C_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Wshadow;-Wstrict-prototypes;-Wmissing-prototypes>"
  "$<$<C_COMPILER_ID:TinyCC>:-std=c11>"
  "$<$<C_COMPILER_ID:MSVC>:/W4;/experimental:c11atomics>")
target_link_libraries(datamunge_c PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
if(UNIX AND NOT APPLE)
  target_link_libraries(datamunge_c PRIVATE m)
endif()
if(WIN32)
  # RtlGenRandom (platform entropy) lives in advapi32.
  if(CMAKE_C_COMPILER_ID STREQUAL "TinyCC")
    target_link_libraries(datamunge_c PRIVATE -ladvapi32)
  else()
    target_link_libraries(datamunge_c PRIVATE advapi32)
  endif()
endif()

if(DATAMUNGE_NN_FAST_FP)
  set_property(SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/linalg_householder.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/reduce.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/elementwise.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/image_io.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/image_ops.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/fft.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/io.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/array_io.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/random.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/calibration.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/kernel.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/metrics.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/confusion_plot.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/audio.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/blas.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/gemm.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/conv.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/attention.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/blas_generic.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/blas_avx2.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/blas_avx512.c"
    APPEND PROPERTY COMPILE_OPTIONS
    "$<$<COMPILE_LANG_AND_ID:C,GNU,Clang,AppleClang>:-fno-trapping-math;-fno-math-errno>")
endif()
# The in-house BLAS (src/datamunge/nn/blas_kernels.h) is compiled once per
# instruction set; the C dispatcher picks a unit at run time from the CPU features, so
# the library itself stays buildable for the baseline ISA. The -m flags apply
# to those units only (never -march=native, which Nix strips anyway).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/blas_avx512.c" APPEND PROPERTY COMPILE_OPTIONS
    -mavx512f -mavx512vl -mavx512dq -mavx512bw -mfma -ffp-contract=fast)
  set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/blas_avx2.c" APPEND PROPERTY COMPILE_OPTIONS
    -mavx2 -mfma -ffp-contract=fast)
  set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/blas_generic.c" APPEND PROPERTY COMPILE_OPTIONS
    -ffp-contract=fast)
endif()
