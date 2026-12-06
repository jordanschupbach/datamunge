# Builds and installs the datamunge core from a source checkout into a private prefix, for language
# packages installed in self-contained mode (DATAMUNGE_USE_SYSTEM_LIB=0). Script mode only:
#
#   cmake -DDATAMUNGE_SOURCE_DIR=<repo> -DDATAMUNGE_CORE_PREFIX=<prefix> \
#         [-DDATAMUNGE_CORE_BUILD_DIR=<dir>] [-DDATAMUNGE_CORE_JOBS=<n>] -P cmake/BuildBundledCore.cmake
#
# The result is <prefix>/lib/pkgconfig/datamunge.pc (and the CMake package) describing a static,
# position-independent libdatamunge_cpp.a and libdatamunge_c.a that the package links into its native library, so the
# installed binding needs no separate core at run time. The optional native data assets and Arrow
# are left out (they are also off by default) so the build needs only a C++23 compiler and CMake.
# DATAMUNGE_CORE_BUILD_DIR (default <prefix>-build), or the environment variable of that name,
# lets repeated package builds reuse one incremental build tree.

if(NOT DATAMUNGE_SOURCE_DIR OR NOT EXISTS "${DATAMUNGE_SOURCE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "BuildBundledCore: DATAMUNGE_SOURCE_DIR must name the datamunge source checkout")
endif()
if(NOT DATAMUNGE_CORE_PREFIX)
  message(FATAL_ERROR "BuildBundledCore: DATAMUNGE_CORE_PREFIX is required")
endif()
if(NOT DATAMUNGE_CORE_BUILD_DIR AND DEFINED ENV{DATAMUNGE_CORE_BUILD_DIR})
  set(DATAMUNGE_CORE_BUILD_DIR "$ENV{DATAMUNGE_CORE_BUILD_DIR}")
endif()
if(NOT DATAMUNGE_CORE_BUILD_DIR)
  set(DATAMUNGE_CORE_BUILD_DIR "${DATAMUNGE_CORE_PREFIX}-build")
endif()
if(NOT DATAMUNGE_CORE_JOBS AND "$ENV{CMAKE_BUILD_PARALLEL_LEVEL}" MATCHES "^[1-9][0-9]*$")
  set(DATAMUNGE_CORE_JOBS "$ENV{CMAKE_BUILD_PARALLEL_LEVEL}")
endif()
if(NOT DATAMUNGE_CORE_JOBS)
  cmake_host_system_information(RESULT DATAMUNGE_CORE_JOBS QUERY NUMBER_OF_LOGICAL_CORES)
endif()

function(_datamunge_run)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "BuildBundledCore: command failed (${rc}): ${ARGN}")
  endif()
endfunction()

_datamunge_run(
  "${CMAKE_COMMAND}" -S "${DATAMUNGE_SOURCE_DIR}" -B "${DATAMUNGE_CORE_BUILD_DIR}"
  # datamunge.pc records the configure-time prefix, so configure for this one.
  "-DCMAKE_INSTALL_PREFIX=${DATAMUNGE_CORE_PREFIX}"
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib -DDATAMUNGE_BUILD_SHARED=OFF
  -DDATAMUNGE_BUILD_C=ON -DDATAMUNGE_BUILD_CPP=ON
  -DDATAMUNGE_ENABLE_DATA_ASSETS=OFF -DDATAMUNGE_ENABLE_ARROW=OFF
)
_datamunge_run("${CMAKE_COMMAND}" --build "${DATAMUNGE_CORE_BUILD_DIR}" --target datamunge_cpp -j "${DATAMUNGE_CORE_JOBS}")
_datamunge_run("${CMAKE_COMMAND}" --install "${DATAMUNGE_CORE_BUILD_DIR}" --prefix "${DATAMUNGE_CORE_PREFIX}")
message(STATUS "BuildBundledCore: datamunge installed into ${DATAMUNGE_CORE_PREFIX}")
