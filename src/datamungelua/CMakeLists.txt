cmake_minimum_required(VERSION 3.16)

project(
  datamungelua
  VERSION 0.0.1
  LANGUAGES CXX
)

include(GNUInstallDirs)

find_package(Lua REQUIRED)
# The datamunge core, installed (default) or built from source and linked statically
# (DATAMUNGE_USE_SYSTEM_LIB=OFF); a staged package carries the module in cmake/.
if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/cmake/DatamungeBindingCore.cmake")
  include("${CMAKE_CURRENT_LIST_DIR}/cmake/DatamungeBindingCore.cmake")
else()
  include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/DatamungeBindingCore.cmake")
endif()

# The module sources come from Rosetta (just prebuild-lua, scripts/prebuild_bindings.py lua):
# src/datamunge_lua_wrap*.cpp, generated from rosetta/bindings.hpp and rosetta/policy.json.
# A staged package (scripts/stage_package.py) carries the generated parts in native/.
if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/native")
  set(DATAMUNGE_SRC_DIR "${CMAKE_CURRENT_LIST_DIR}/native")
else()
  get_filename_component(DATAMUNGE_SRC_DIR "${CMAKE_CURRENT_LIST_DIR}/.." REALPATH)
endif()
file(GLOB GENERATED_SOURCES CONFIGURE_DEPENDS "${DATAMUNGE_SRC_DIR}/datamunge_lua_wrap*.cpp")
if(NOT GENERATED_SOURCES)
  message(FATAL_ERROR "No generated Lua binding sources in ${DATAMUNGE_SRC_DIR}: run `just prebuild-lua`")
endif()
set(LUA_LOADER_FILE "${CMAKE_CURRENT_LIST_DIR}/datamunge.lua")
# LuaCATS stub: documentation for editors (lua-language-server, mep), never loaded at run time.
set(LUA_META_FILE "${CMAKE_CURRENT_LIST_DIR}/library/datamunge.lua")

get_target_property(DATAMUNGE_INSTALLED_INCLUDE_DIRS datamunge::datamunge INTERFACE_INCLUDE_DIRECTORIES)
if(NOT DATAMUNGE_INSTALLED_INCLUDE_DIRS)
  get_filename_component(DATAMUNGE_REPO_INCLUDE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../include" REALPATH)
  set(DATAMUNGE_INSTALLED_INCLUDE_DIRS "${DATAMUNGE_REPO_INCLUDE_DIR}")
endif()

add_library(datamunge MODULE ${GENERATED_SOURCES})
set_target_properties(
  datamunge
  PROPERTIES CXX_STANDARD 23
             CXX_STANDARD_REQUIRED ON
             POSITION_INDEPENDENT_CODE ON
             PREFIX ""
             OUTPUT_NAME "datamunge"
)

# The generated sources include datamungelua/rosetta/bindings.hpp relative to src/.
target_include_directories(datamunge PRIVATE ${DATAMUNGE_INSTALLED_INCLUDE_DIRS} "${DATAMUNGE_SRC_DIR}" ${LUA_INCLUDE_DIR})

# Lua C modules take the Lua API from the interpreter that loads them: link liblua only on Windows
# (import library); elsewhere leave its symbols undefined, as LuaRocks' builtin modules do.
target_link_libraries(datamunge PRIVATE datamunge::datamunge)
if(WIN32)
  target_link_libraries(datamunge PRIVATE ${LUA_LIBRARIES})
elseif(APPLE)
  target_link_options(datamunge PRIVATE -undefined dynamic_lookup)
endif()

# Install directories: <prefix>/lib/lua and <prefix>/share/lua by default; the LuaRocks rockspec
# points them at the rock's $(LIBDIR) and $(LUADIR).
set(DATAMUNGE_LUA_CMOD_DIR "${CMAKE_INSTALL_LIBDIR}/lua" CACHE STRING "Install directory of the native module")
set(DATAMUNGE_LUA_LMOD_DIR "${CMAKE_INSTALL_DATADIR}/lua" CACHE STRING "Install directory of the Lua loader")
set(DATAMUNGE_LUA_META_DIR "${CMAKE_INSTALL_DATADIR}/lua/library" CACHE STRING "Install directory of the LuaCATS stub")
install(TARGETS datamunge DESTINATION "${DATAMUNGE_LUA_CMOD_DIR}")

install(FILES "${LUA_LOADER_FILE}" DESTINATION "${DATAMUNGE_LUA_LMOD_DIR}")
install(FILES "${LUA_META_FILE}" DESTINATION "${DATAMUNGE_LUA_META_DIR}")
