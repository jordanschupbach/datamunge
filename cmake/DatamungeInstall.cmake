set(PKG_CONFIG_VERSION "${PROJECT_VERSION}")
set(PKG_CONFIG_LIB_SUBDIR "${datamunge_install_subdir}")
set(PKG_CONFIG_INCLUDE_DIR "${datamunge_install_include}")
set(pkg_config_destination "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
set(pkg_config_math_libraries)
list(REMOVE_DUPLICATES datamunge_math_libraries)
foreach(lib IN LISTS datamunge_math_libraries)
  if(IS_ABSOLUTE "${lib}")
    list(APPEND pkg_config_math_libraries "\"${lib}\"")
  elseif(lib MATCHES "^-")
    list(APPEND pkg_config_math_libraries "${lib}")
  else()
    list(APPEND pkg_config_math_libraries "-l${lib}")
  endif()
endforeach()

# Use prefix-relative paths for an installation that can be staged or moved.
file(RELATIVE_PATH PKG_CONFIG_PREFIX_RELATIVE
  "${CMAKE_INSTALL_FULL_LIBDIR}/pkgconfig" "${CMAKE_INSTALL_PREFIX}")
set(PKG_CONFIG_LIB_DIR "${CMAKE_INSTALL_LIBDIR}")

if(DATAMUNGE_BUILD_C)
  packageProject(
    NAME datamunge_c
    VERSION ${PROJECT_VERSION}
    NAMESPACE datamunge
    BINARY_DIR ${PROJECT_BINARY_DIR}
    INCLUDE_DIR "${PROJECT_SOURCE_DIR}/include"
    INCLUDE_DESTINATION "${datamunge_install_include}"
    INCLUDE_HEADER_PATTERN "*.h"
    VERSION_HEADER datamunge/version.h
    VERSION_HEADER_PREFIX datamunge
    RUNTIME_DESTINATION "${datamunge_install_subdir}"
    COMPATIBILITY SameMajorVersion
    DEPENDENCIES ${datamunge_c_dependencies}
  )
  export(EXPORT datamunge_cTargets
    FILE "${PROJECT_BINARY_DIR}/datamunge_cTargets.cmake" NAMESPACE datamunge::)

  set(PKG_CONFIG_NAME datamunge_c)
  set(PKG_CONFIG_DESCRIPTION "datamunge C17 library")
  set(PKG_CONFIG_CFLAGS "${datamunge_c_pkg_config_flags}")
  set(PKG_CONFIG_LIBS "-L\${libdir} -ldatamunge_c")
  set(PKG_CONFIG_REQUIRES "")
  set(PKG_CONFIG_LIBS_PRIVATE "")
  if(NOT DATAMUNGE_BUILD_SHARED)
    set(private_libs ${CMAKE_THREAD_LIBS_INIT})
    foreach(lib IN LISTS CMAKE_DL_LIBS)
      list(APPEND private_libs "-l${lib}")
    endforeach()
    if(UNIX AND NOT APPLE)
      list(APPEND private_libs -lm)
    elseif(WIN32)
      list(APPEND private_libs -ladvapi32)
    endif()
    if(DATAMUNGE_ENABLE_VULKAN)
      list(APPEND private_libs "-L\"${DATAMUNGE_VULKAN_LIBDIR}\"" -lvulkan)
    endif()
    if(DATAMUNGE_ENABLE_CUBLAS)
      list(APPEND private_libs "-L\"${CUDAToolkit_LIBRARY_DIR}\"" -lcublas)
    endif()
    list(APPEND private_libs ${pkg_config_math_libraries})
    string(JOIN " " native_libs ${private_libs})
    string(APPEND PKG_CONFIG_LIBS " ${native_libs}")
  endif()
  configure_file("${PROJECT_SOURCE_DIR}/datamunge.pc.in" "${PROJECT_BINARY_DIR}/datamunge_c.pc" @ONLY)
  configure_file("${PROJECT_SOURCE_DIR}/datamunge-c.pc.in" "${PROJECT_BINARY_DIR}/datamunge-c.pc" @ONLY)
  install(FILES "${PROJECT_BINARY_DIR}/datamunge_c.pc" "${PROJECT_BINARY_DIR}/datamunge-c.pc"
    DESTINATION "${pkg_config_destination}")
  install(FILES "${PROJECT_SOURCE_DIR}/third_party_licenses/ryu-LICENSE-Boost"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/${PROJECT_NAME}")
endif()

if(DATAMUNGE_BUILD_CPP)
  packageProject(
    NAME datamunge_cpp
    VERSION ${PROJECT_VERSION}
    NAMESPACE datamunge
    BINARY_DIR ${PROJECT_BINARY_DIR}
    INCLUDE_DIR "${PROJECT_SOURCE_DIR}/include"
    INCLUDE_DESTINATION "${datamunge_install_include}"
    INCLUDE_HEADER_PATTERN "*.hpp" "*.i"
    RUNTIME_DESTINATION "${datamunge_install_subdir}"
    COMPATIBILITY SameMajorVersion
    DEPENDENCIES ${datamunge_cpp_dependencies}
  )

  set(PKG_CONFIG_NAME datamunge_cpp)
  set(PKG_CONFIG_DESCRIPTION "datamunge C++23 library")
  set(PKG_CONFIG_CFLAGS "")
  set(PKG_CONFIG_LIBS "-L\${libdir} -ldatamunge_cpp")
  set(PKG_CONFIG_REQUIRES "datamunge_c = ${PROJECT_VERSION}")
  set(PKG_CONFIG_LIBS_PRIVATE "")
  if(NOT DATAMUNGE_BUILD_SHARED)
    # Legacy language bindings also link native archives through C driver commands.
    set(private_libs ${CMAKE_THREAD_LIBS_INIT})
    foreach(lib IN LISTS CMAKE_DL_LIBS)
      list(APPEND private_libs "-l${lib}")
    endforeach()
    if(APPLE)
      list(APPEND private_libs -lc++)
    elseif(UNIX)
      list(APPEND private_libs -lstdc++ -lm)
    endif()
    list(APPEND private_libs ${pkg_config_math_libraries})
    string(JOIN " " PKG_CONFIG_LIBS_PRIVATE ${private_libs})
    # Preserve plain pkg-config --libs for consumers of a bundled static installation.
    string(APPEND PKG_CONFIG_LIBS " ${PKG_CONFIG_LIBS_PRIVATE}")
    set(PKG_CONFIG_LIBS_PRIVATE "")
  endif()
  configure_file("${PROJECT_SOURCE_DIR}/datamunge.pc.in" "${PROJECT_BINARY_DIR}/datamunge_cpp.pc" @ONLY)

  # The existing metadata denotes the C++ API. Keep that lookup for current bindings and reports.
  set(PKG_CONFIG_NAME datamunge)
  set(PKG_CONFIG_REQUIRES "datamunge_cpp = ${PROJECT_VERSION}")
  set(PKG_CONFIG_LIBS "")
  configure_file("${PROJECT_SOURCE_DIR}/datamunge.pc.in" "${PROJECT_BINARY_DIR}/datamunge.pc" @ONLY)
  install(FILES "${PROJECT_BINARY_DIR}/datamunge_cpp.pc" "${PROJECT_BINARY_DIR}/datamunge.pc"
    DESTINATION "${pkg_config_destination}")

  configure_file("${PROJECT_SOURCE_DIR}/cmake/DatamungeCompatConfig.cmake.in"
    "${PROJECT_BINARY_DIR}/datamungeConfig.cmake" @ONLY)
  include(CMakePackageConfigHelpers)
  write_basic_package_version_file("${PROJECT_BINARY_DIR}/datamungeConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
  install(FILES "${PROJECT_BINARY_DIR}/datamungeConfig.cmake"
                "${PROJECT_BINARY_DIR}/datamungeConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/${datamunge_install_subdir}")
  install(FILES "${PROJECT_SOURCE_DIR}/third_party_licenses/mep-cad-LICENSE"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/${PROJECT_NAME}")
endif()
