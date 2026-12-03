# Provides the imported target datamunge::datamunge for a language binding's CMake project
# (src/datamunge<lang>/CMakeLists.txt), in either packaging mode (plans/native-packaging.md):
#
#   DATAMUNGE_USE_SYSTEM_LIB=ON (default): the installed core, through its CMake package or, failing
#     that, pkg-config (datamunge.pc). Installed binding libraries keep an rpath to it.
#   DATAMUNGE_USE_SYSTEM_LIB=OFF: the core built from source at configure time by
#     BuildBundledCore.cmake (static and position-independent) and linked into the binding, so the
#     installed binding needs no separate libdatamunge. DATAMUNGE_SOURCE_DIR (cache or environment)
#     names the checkout (default: the repository holding this file); DATAMUNGE_CORE_BUILD_DIR (cache or environment)
#     reuses one incremental core build tree.
#
# The default also follows the environment variable DATAMUNGE_USE_SYSTEM_LIB (0 selects OFF), so
# package managers that drive CMake (LuaRocks, SWI-Prolog packs, MSBuild, ...) pass it through.
# Sets DATAMUNGE_CORE_STATIC when the bundled static core is used.

if(TARGET datamunge::datamunge)
  return()
endif()

if(NOT DEFINED DATAMUNGE_USE_SYSTEM_LIB)
  if("$ENV{DATAMUNGE_USE_SYSTEM_LIB}" STREQUAL "0")
    set(_datamunge_default OFF)
  else()
    set(_datamunge_default ON)
  endif()
  option(DATAMUNGE_USE_SYSTEM_LIB "Link the installed datamunge core (OFF: build it from source and link it statically)"
         ${_datamunge_default})
endif()

set(DATAMUNGE_CORE_STATIC FALSE)
if(NOT DATAMUNGE_USE_SYSTEM_LIB)
  if(DEFINED ENV{DATAMUNGE_SOURCE_DIR})
    set(_datamunge_repo "$ENV{DATAMUNGE_SOURCE_DIR}")
  else()
    get_filename_component(_datamunge_repo "${CMAKE_CURRENT_LIST_DIR}/.." REALPATH)
  endif()
  set(DATAMUNGE_SOURCE_DIR "${_datamunge_repo}" CACHE PATH "datamunge source checkout for the bundled core")
  if(NOT EXISTS "${DATAMUNGE_SOURCE_DIR}/cmake/BuildBundledCore.cmake")
    message(FATAL_ERROR "datamunge: DATAMUNGE_USE_SYSTEM_LIB=OFF builds the core from source; set DATAMUNGE_SOURCE_DIR "
                        "(cache or environment) to a datamunge checkout")
  endif()
  if(NOT DEFINED DATAMUNGE_CORE_BUILD_DIR AND DEFINED ENV{DATAMUNGE_CORE_BUILD_DIR})
    set(DATAMUNGE_CORE_BUILD_DIR "$ENV{DATAMUNGE_CORE_BUILD_DIR}")
  endif()
  set(_datamunge_prefix "${CMAKE_BINARY_DIR}/datamunge-core")
  set(_datamunge_args -DDATAMUNGE_SOURCE_DIR=${DATAMUNGE_SOURCE_DIR} -DDATAMUNGE_CORE_PREFIX=${_datamunge_prefix})
  if(DATAMUNGE_CORE_BUILD_DIR)
    list(APPEND _datamunge_args -DDATAMUNGE_CORE_BUILD_DIR=${DATAMUNGE_CORE_BUILD_DIR})
  endif()
  message(STATUS "datamunge: building the bundled core from ${DATAMUNGE_SOURCE_DIR}")
  execute_process(COMMAND "${CMAKE_COMMAND}" ${_datamunge_args} -P "${DATAMUNGE_SOURCE_DIR}/cmake/BuildBundledCore.cmake"
                  RESULT_VARIABLE _datamunge_rc)
  if(NOT _datamunge_rc EQUAL 0)
    message(FATAL_ERROR "datamunge: building the bundled core failed")
  endif()
  find_package(PkgConfig REQUIRED)
  set(_datamunge_pc_path "$ENV{PKG_CONFIG_PATH}")
  set(ENV{PKG_CONFIG_PATH} "${_datamunge_prefix}/lib/pkgconfig")
  pkg_check_modules(DATAMUNGE_PC REQUIRED IMPORTED_TARGET datamunge)
  set(ENV{PKG_CONFIG_PATH} "${_datamunge_pc_path}")
  set(DATAMUNGE_CORE_STATIC TRUE)
else()
  find_package(datamunge CONFIG QUIET)
  if(NOT datamunge_FOUND)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(DATAMUNGE_PC REQUIRED IMPORTED_TARGET datamunge)
  endif()
  # Installed binding libraries find the shared core where they were linked against it.
  set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)
endif()

if(TARGET PkgConfig::DATAMUNGE_PC AND NOT TARGET datamunge::datamunge)
  add_library(datamunge::datamunge INTERFACE IMPORTED)
  set_target_properties(datamunge::datamunge PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${DATAMUNGE_PC_INCLUDE_DIRS}"
                                                        INTERFACE_LINK_LIBRARIES PkgConfig::DATAMUNGE_PC)
endif()
