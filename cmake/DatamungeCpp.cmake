file(GLOB_RECURSE cxx_sources CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/src/datamunge/*.cpp")
if(NOT DATAMUNGE_ENABLE_DATA_ASSETS)
  list(FILTER cxx_sources EXCLUDE REGEX "/datasets/preparation/")
endif()
add_library(datamunge_cpp ${datamunge_library_type} ${cxx_sources})
set_target_properties(datamunge_cpp PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON
                                               LINKER_LANGUAGE CXX POSITION_INDEPENDENT_CODE ON)
target_compile_features(datamunge_cpp PUBLIC cxx_std_23)
target_include_directories(datamunge_cpp PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${datamunge_install_include}>")
# The C library is a link dependency. Its object files are never compiled into the C++ target.
if(DATAMUNGE_BUILD_C)
  target_link_libraries(datamunge_cpp PUBLIC datamunge_c)
else()
  target_link_libraries(datamunge_cpp PUBLIC datamunge::datamunge_c)
endif()
target_link_libraries(datamunge_cpp PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
if(WIN32)
  set_target_properties(datamunge_cpp PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
elseif(APPLE)
  set_target_properties(datamunge_cpp PROPERTIES INSTALL_RPATH "@loader_path" INSTALL_RPATH_USE_LINK_PATH ON)
elseif(UNIX)
  set_target_properties(datamunge_cpp PROPERTIES INSTALL_RPATH "$ORIGIN" INSTALL_RPATH_USE_LINK_PATH ON)
endif()
add_library(datamunge::datamunge ALIAS datamunge_cpp)

if(DATAMUNGE_ENABLE_LITERT)
  find_path(LITERT_INCLUDE_DIR litert/c/litert_compiled_model.h)
  find_library(LITERT_LIBRARY LiteRt)
  if(NOT LITERT_INCLUDE_DIR OR NOT LITERT_LIBRARY)
    message(FATAL_ERROR "DATAMUNGE_ENABLE_LITERT requires the LiteRT C SDK")
  endif()
  target_include_directories(datamunge_cpp SYSTEM PRIVATE ${LITERT_INCLUDE_DIR})
  target_link_libraries(datamunge_cpp PRIVATE ${LITERT_LIBRARY})
  target_compile_definitions(datamunge_cpp PRIVATE DATAMUNGE_ENABLE_LITERT=1)
endif()
if(DATAMUNGE_ENABLE_SAVED_MODEL_HTTP)
  if(NOT DATAMUNGE_ENABLE_TENSORFLOW)
    message(FATAL_ERROR "DATAMUNGE_ENABLE_SAVED_MODEL_HTTP requires DATAMUNGE_ENABLE_TENSORFLOW=ON")
  endif()
  find_path(LIBEVENT_INCLUDE_DIR event2/http.h)
  find_library(LIBEVENT_LIBRARY event)
  if(NOT LIBEVENT_INCLUDE_DIR OR NOT LIBEVENT_LIBRARY)
    message(FATAL_ERROR "DATAMUNGE_ENABLE_SAVED_MODEL_HTTP requires Libevent headers and library")
  endif()
  target_include_directories(datamunge_cpp SYSTEM PRIVATE ${LIBEVENT_INCLUDE_DIR})
  target_link_libraries(datamunge_cpp PRIVATE ${LIBEVENT_LIBRARY})
  target_compile_definitions(datamunge_cpp PRIVATE DATAMUNGE_ENABLE_SAVED_MODEL_HTTP=1)
endif()
if(DATAMUNGE_ENABLE_TENSORFLOW)
  find_path(TENSORFLOW_INCLUDE_DIR tensorflow/cc/saved_model/loader.h)
  find_library(TENSORFLOW_CC_LIBRARY tensorflow_cc)
  find_library(TENSORFLOW_FRAMEWORK_LIBRARY tensorflow_framework)
  if(NOT TENSORFLOW_INCLUDE_DIR OR NOT TENSORFLOW_CC_LIBRARY OR NOT TENSORFLOW_FRAMEWORK_LIBRARY)
    message(FATAL_ERROR "DATAMUNGE_ENABLE_TENSORFLOW requires TensorFlow C++ SDK headers and libraries")
  endif()
  target_include_directories(datamunge_cpp SYSTEM PRIVATE ${TENSORFLOW_INCLUDE_DIR})
  target_link_libraries(datamunge_cpp PRIVATE ${TENSORFLOW_CC_LIBRARY} ${TENSORFLOW_FRAMEWORK_LIBRARY})
  target_compile_definitions(datamunge_cpp PRIVATE DATAMUNGE_ENABLE_TENSORFLOW=1)
endif()
if(DATAMUNGE_ENABLE_MUJOCO)
  # Only the headless C API is needed; upstream's viewer config also requires OpenGL.
  find_path(MUJOCO_INCLUDE_DIR mujoco/mujoco.h)
  find_library(MUJOCO_LIBRARY mujoco)
  if(NOT MUJOCO_INCLUDE_DIR OR NOT MUJOCO_LIBRARY)
    message(FATAL_ERROR "DATAMUNGE_ENABLE_MUJOCO requires MuJoCo >=3.3 headers and library")
  endif()
  target_include_directories(datamunge_cpp PRIVATE ${MUJOCO_INCLUDE_DIR})
  target_link_libraries(datamunge_cpp PRIVATE ${MUJOCO_LIBRARY})
  target_compile_definitions(datamunge_cpp PRIVATE DATAMUNGE_ENABLE_MUJOCO=1)
endif()
# CAD predicates and geometric tolerances require individually rounded operations.
# Preserve the source kernel's arithmetic on ARM as well as x86.
file(GLOB cad_kernel_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/cad/*.cpp")
set_source_files_properties(${cad_kernel_sources} PROPERTIES COMPILE_OPTIONS
  "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-ffp-contract=off>;$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/fp:strict>")
target_compile_options(datamunge_cpp PUBLIC "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/permissive->")

# The nn kernels never read floating-point exception flags or math errno. Under
# GCC's default trapping-math semantics a float compare may trap, so the
# compiler refuses to if-convert the selects in ReLU masks, pooling argmax and
# similar loops and they run as scalar branches (10-15x slower than the
# vectorised form). Results are bit-identical either way.
if(DATAMUNGE_NN_FAST_FP)
  file(GLOB nn_kernel_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/nn/*.cpp")
  set_source_files_properties(${nn_kernel_sources} PROPERTIES COMPILE_OPTIONS
    "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-fno-trapping-math;-fno-math-errno>")
endif()

# Native dataset adapters are optional for minimal library consumers. The docs
# shell enables them explicitly; a disabled build keeps a diagnostic API stub.
if(DATAMUNGE_ENABLE_DATA_ASSETS)
  # Header-only and compiled in privately: a build-time dependency, never a runtime one.
  find_package(nlohmann_json 3.10 QUIET)
  if(NOT nlohmann_json_FOUND AND NOT TARGET nlohmann_json::nlohmann_json)
    include(cmake/CPM.cmake)
    CPMAddPackage(
      NAME nlohmann_json
      VERSION 3.11.3
      URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
      URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
      DOWNLOAD_ONLY YES)
    add_library(nlohmann_json::nlohmann_json INTERFACE IMPORTED GLOBAL)
    set_target_properties(nlohmann_json::nlohmann_json PROPERTIES INTERFACE_INCLUDE_DIRECTORIES
                                                                  "${nlohmann_json_SOURCE_DIR}/include")
  endif()
  target_compile_definitions(datamunge_cpp PRIVATE DATAMUNGE_ENABLE_DATA_ASSETS=1)
  target_link_libraries(datamunge_cpp PRIVATE $<BUILD_INTERFACE:nlohmann_json::nlohmann_json>)
  if(DATAMUNGE_ENABLE_HDF5)
    find_package(HDF5 REQUIRED COMPONENTS CXX)
    target_compile_definitions(datamunge_cpp PRIVATE DATAMUNGE_ENABLE_HDF5=1)
    target_link_libraries(datamunge_cpp PRIVATE ${HDF5_CXX_LIBRARIES})
    target_include_directories(datamunge_cpp PRIVATE ${HDF5_INCLUDE_DIRS})
  endif()
endif()

if(DATAMUNGE_ENABLE_ARROW)
  find_package(Arrow CONFIG QUIET)
  if(Arrow_FOUND)
    if(TARGET Arrow::arrow_shared)
      target_link_libraries(datamunge_cpp PUBLIC Arrow::arrow_shared)
    elseif(TARGET Arrow::arrow_static)
      target_link_libraries(datamunge_cpp PUBLIC Arrow::arrow_static)
    elseif(TARGET Arrow::arrow)
      target_link_libraries(datamunge_cpp PUBLIC Arrow::arrow)
    else()
      message(WARNING "Arrow was found, but no supported Arrow target was exported.")
    endif()
    target_compile_definitions(datamunge_cpp PUBLIC DATAMUNGE_HAVE_ARROW=1)
    list(APPEND datamunge_cpp_dependencies "Arrow CONFIG")
  else()
    message(STATUS "Apache Arrow not found; building without Arrow integration.")
  endif()
endif()
# A C++-only build may configure its own path when using a prebuilt C library.
if(NOT DATAMUNGE_BUILD_C AND DATAMUNGE_X11_LIBRARY)
  set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/datamunge/plot/render.cpp" APPEND PROPERTY COMPILE_DEFINITIONS
    "DATAMUNGE_X11_LIBRARY=\"${DATAMUNGE_X11_LIBRARY}\"")
endif()

# A private standard-library PCH helps clean builds. Keep sources with different
# floating-point, ISA or preprocessor options on their own compilation paths.
option(DATAMUNGE_PRECOMPILE_HEADERS "Precompile common C++ headers for the core" OFF)
if(DATAMUNGE_PRECOMPILE_HEADERS AND COMMAND target_precompile_headers)
  target_precompile_headers(datamunge_cpp PRIVATE <algorithm> <cmath> <cstdint> <memory> <stdexcept> <string> <vector>)
  foreach(source IN LISTS cxx_sources)
    get_source_file_property(source_options "${source}" COMPILE_OPTIONS)
    get_source_file_property(source_definitions "${source}" COMPILE_DEFINITIONS)
    if(source_options OR source_definitions)
      set_source_files_properties("${source}" PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
    endif()
  endforeach()
endif()

if(DATAMUNGE_ENABLE_DATA_ASSETS)
  add_executable(datamunge-prepare-data tools/prepare_example_data.cpp)
  target_compile_features(datamunge-prepare-data PRIVATE cxx_std_23)
  target_link_libraries(datamunge-prepare-data PRIVATE datamunge_cpp)
  # The core installs in a versioned library directory; keep the CLI usable
  # after installation and when the complete installation prefix is moved.
  if(APPLE)
    set_property(TARGET datamunge-prepare-data PROPERTY INSTALL_RPATH
      "@loader_path/../${CMAKE_INSTALL_LIBDIR}/${datamunge_install_subdir}")
  elseif(UNIX)
    set_property(TARGET datamunge-prepare-data PROPERTY INSTALL_RPATH
      "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}/${datamunge_install_subdir}")
  endif()
  install(TARGETS datamunge-prepare-data RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
