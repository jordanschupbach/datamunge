cmake_minimum_required(VERSION 3.21)

project(
  datamunge
  VERSION 0.0.1
  LANGUAGES NONE
)

# An unspecified single-configuration build should be usable for production and
# performance comparisons. Explicit Debug builds and multi-config generators
# retain their normal configuration selection.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Report builds enable the optional C++ data tools. The default build needs no dataset SDK.
option(DATAMUNGE_ENABLE_DATA_ASSETS "Enable native report dataset acquisition and preparation" OFF)
# Only the NYU depth and Keras style-transfer adapters read HDF5; the others never need it.
option(DATAMUNGE_ENABLE_HDF5 "Enable the HDF5-backed dataset adapters (depth, style; HDF5 C++ required)" OFF)

option(DATAMUNGE_ENABLE_LITERT "Enable TensorFlow Lite inference with the LiteRT C SDK" OFF)
option(DATAMUNGE_ENABLE_SAVED_MODEL_HTTP "Enable the loopback SavedModel HTTP adapter (Libevent required)" OFF)
option(DATAMUNGE_ENABLE_TENSORFLOW "Enable SavedModel serving with the TensorFlow C++ SDK" OFF)

option(DATAMUNGE_ENABLE_MUJOCO "Enable optional MuJoCo reference backend (native articulated physics is always available)" OFF)

option(DATAMUNGE_ENABLE_ARROW "Enable Apache Arrow integration when available (changes public headers and adds a link dependency)" OFF)
option(DATAMUNGE_USE_BLAS "Use an external CBLAS (Accelerate/OpenBLAS) for nn GEMM instead of the in-house kernels (comparison only)" OFF)
option(DATAMUNGE_USE_LAPACK "Use an external LAPACK (Accelerate, OpenBLAS's or another) for large nn decompositions instead of the built-in kernels" OFF)
option(DATAMUNGE_ENABLE_CUDA "Enable native CUDA Driver API compute (runtime NVIDIA driver required)" OFF)
option(DATAMUNGE_ENABLE_CUBLAS "cuBLAS comparison path for Context::matmul (in-house kernels are the default; CUDA toolkit required)" OFF)
option(DATAMUNGE_ENABLE_VULKAN "Enable native Vulkan compute (Vulkan 1.3 headers/loader required)" OFF)

if(PROJECT_SOURCE_DIR STREQUAL PROJECT_BINARY_DIR)
  message(
    FATAL_ERROR
      "In-source builds not allowed. Please make a new directory (called a build directory) and run CMake from there."
  )
endif()

option(DATAMUNGE_BUILD_C "Build the datamunge_c library from source" ON)
option(DATAMUNGE_BUILD_CPP "Build datamunge_cpp, the C++ interface to datamunge_c" ON)
# The plot viewer resolves Xlib only when opened. The environment override
# precedes this optional path, followed by the platform's usual library names.
set(DATAMUNGE_X11_LIBRARY "" CACHE STRING "libX11 path the plot viewer tries at run time (empty: loader search)")
if(NOT DATAMUNGE_BUILD_C AND NOT DATAMUNGE_BUILD_CPP)
  message(FATAL_ERROR "Enable at least one of DATAMUNGE_BUILD_C and DATAMUNGE_BUILD_CPP")
endif()
if(DATAMUNGE_BUILD_C)
  enable_language(C)
endif()
if(DATAMUNGE_BUILD_CPP)
  enable_language(CXX)
endif()

include(GNUInstallDirs)
include(cmake/PackageProject.cmake)
find_package(Threads REQUIRED)
set(datamunge_install_include "${CMAKE_INSTALL_INCLUDEDIR}/${PROJECT_NAME}-${PROJECT_VERSION}")
set(datamunge_install_subdir "${PROJECT_NAME}-${PROJECT_VERSION}")

option(DATAMUNGE_BUILD_SHARED "Build shared libraries (OFF: static, position-independent)" ON)
if(DATAMUNGE_BUILD_SHARED)
  set(datamunge_library_type SHARED)
else()
  set(datamunge_library_type STATIC)
  list(APPEND datamunge_c_dependencies Threads)
  list(APPEND datamunge_cpp_dependencies Threads)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(DATAMUNGE_BUILD_CPP)
  set(CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
endif()

# Treat compiler warnings in this project's native targets as build failures.
if(MSVC)
  add_compile_options(/WX)
else()
  add_compile_options("$<$<COMPILE_LANG_AND_ID:C,GNU,Clang,AppleClang>:-Werror>"
                      "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Werror>")
endif()

option(DATAMUNGE_NN_FAST_FP "Compile the nn kernels with -fno-trapping-math -fno-math-errno" ON)

set(datamunge_cpp_dependencies "datamunge_c ${PROJECT_VERSION} EXACT CONFIG" ${datamunge_cpp_dependencies})
if(DATAMUNGE_BUILD_C)
  include(cmake/DatamungeC.cmake)
  list(APPEND datamunge_native_targets datamunge_c)
else()
  find_package(datamunge_c ${PROJECT_VERSION} EXACT CONFIG REQUIRED)
  get_target_property(datamunge_c_type datamunge::datamunge_c TYPE)
  if(DATAMUNGE_BUILD_SHARED AND datamunge_c_type STREQUAL "STATIC_LIBRARY")
    message(FATAL_ERROR
      "A shared datamunge_cpp needs a shared datamunge_c to keep the C ABI in its own library. "
      "Use a shared C installation or set DATAMUNGE_BUILD_SHARED=OFF.")
  endif()
endif()
if(DATAMUNGE_BUILD_CPP)
  include(cmake/DatamungeCpp.cmake)
  list(APPEND datamunge_native_targets datamunge_cpp)
endif()

include(cmake/DatamungeBackends.cmake)
include(cmake/DatamungeInstall.cmake)

if(PROJECT_IS_TOP_LEVEL AND DATAMUNGE_BUILD_C
   AND EXISTS "${PROJECT_SOURCE_DIR}/tests/c/datasets/rebot_sources_test.c"
   AND EXISTS "${PROJECT_SOURCE_DIR}/examples/cad/rebot-assets.json")
  add_executable(run_rebot_manifest_check EXCLUDE_FROM_ALL tests/c/datasets/rebot_sources_test.c)
  set_target_properties(run_rebot_manifest_check PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED ON EXPORT_COMPILE_COMMANDS OFF)
  target_link_libraries(run_rebot_manifest_check PRIVATE datamunge_c)
  if(CMAKE_C_COMPILER_ID STREQUAL "TinyCC" AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND DATAMUNGE_BUILD_SHARED)
    # CMake does not supply a build-tree RPATH for TinyCC.
    target_link_options(run_rebot_manifest_check PRIVATE "-Wl,-rpath,$<TARGET_FILE_DIR:datamunge_c>")
  endif()
  add_custom_target(check-rebot-manifest
    COMMAND "${CMAKE_COMMAND}"
      "-DCHECKER=$<TARGET_FILE:run_rebot_manifest_check>"
      "-DMANIFEST=${PROJECT_SOURCE_DIR}/examples/cad/rebot-assets.json"
      -P "${PROJECT_SOURCE_DIR}/tests/c/datasets/check_rebot_manifest.cmake"
    DEPENDS run_rebot_manifest_check
    VERBATIM)
endif()
