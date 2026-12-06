cmake_minimum_required(VERSION 3.21)

# Read the reference data without adding a JSON parser to the C test executable.
file(READ "${MANIFEST}" json)
string(JSON revision GET "${json}" revision)
string(JSON file_count LENGTH "${json}" files)
set(expected "${revision}\n")
if(file_count GREATER 0)
  math(EXPR last_file "${file_count} - 1")
  foreach(i RANGE ${last_file})
    string(JSON path GET "${json}" files ${i} path)
    string(JSON size GET "${json}" files ${i} size)
    string(JSON sha256 GET "${json}" files ${i} sha256)
    string(APPEND expected "${path}\t${size}\t${sha256}\n")
  endforeach()
endif()

execute_process(
  COMMAND "${CHECKER}" --dump
  OUTPUT_VARIABLE compiled
  COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\r\n" "\n" compiled "${compiled}")
if(NOT compiled STREQUAL expected)
  message(FATAL_ERROR "Compiled DevArm manifest differs from ${MANIFEST}")
endif()
message(STATUS "Verified the DevArm revision and all ${file_count} asset fingerprints.")
