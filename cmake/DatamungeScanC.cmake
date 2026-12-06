# Collect both lists in one traversal. The trailing slash marks directories,
# including directories with names that end in .c.
find_program(find_tool NAMES find REQUIRED NO_CMAKE_FIND_ROOT_PATH)
execute_process(COMMAND "${find_tool}" -H "${source_root}" -type d -printf [[%p/\n]]
  -o -name "*.c" -print OUTPUT_VARIABLE entries OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE scan_result ERROR_QUIET)
if(scan_result STREQUAL "0")
  string(REPLACE "\n" ";" directories "${entries}")
  set(sources "${directories}")
  list(FILTER sources EXCLUDE REGEX "/$")
  list(FILTER directories INCLUDE REGEX "/$")
  list(TRANSFORM directories REPLACE "/$" "")
else()
  # Some Linux environments supply a find without -printf.
  execute_process(COMMAND "${find_tool}" -H "${source_root}" -type d -print
    OUTPUT_VARIABLE directories OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  execute_process(COMMAND "${find_tool}" -H "${source_root}" -name "*.c" ! -type d -print
    OUTPUT_VARIABLE sources OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  string(REPLACE "\n" ";" directories "${directories}")
  string(REPLACE "\n" ";" sources "${sources}")
endif()
list(SORT sources)
list(JOIN sources "\n" sources)
string(APPEND sources "\n")
if(EXISTS "${source_list}")
  file(READ "${source_list}" previous_sources)
endif()
if(NOT sources STREQUAL previous_sources)
  file(WRITE "${source_list}.tmp" "${sources}")
  file(RENAME "${source_list}.tmp" "${source_list}")
endif()

# Ninja learns newly added directories and treats removed directories as dirty inputs.
list(PREPEND directories "${source_list}")
list(TRANSFORM directories REPLACE "\\$" "$$")
list(TRANSFORM directories REPLACE " " [[\\ ]])
list(TRANSFORM directories REPLACE "#" [[\\#]])
list(POP_FRONT directories output)
list(JOIN directories " " inputs)
file(WRITE "${source_list}.d" "${output}: ${inputs}\n")
