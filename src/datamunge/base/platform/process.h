/** @file process.h
 *  @brief Private portability layer for running a program without a shell. */
#ifndef DATAMUNGE_BASE_PLATFORM_PROCESS_H
#define DATAMUNGE_BASE_PLATFORM_PROCESS_H

#include <datamunge/base/text.h>

/** @brief Outcome of starting and waiting for a child process. */
typedef enum datamunge_process_result {
  DATAMUNGE_PROCESS_EXITED,       /**< The program exited normally. */
  DATAMUNGE_PROCESS_START_FAILED, /**< The program could not be started. */
  DATAMUNGE_PROCESS_WAIT_FAILED,  /**< Waiting for the child failed. */
  DATAMUNGE_PROCESS_TERMINATED    /**< The program was terminated by a signal. */
} datamunge_process_result;

/** @brief Run a program from PATH with inherited environment and standard streams.
 *  @param argv Mutable, NULL-terminated argument vector, with program name first.
 *  @param code Receives the exit code, or -1 when no exit code is available.
 *  @return Process outcome. */
datamunge_process_result datamunge_process_run(char* const* argv, int* code);

/** @brief POSIX PATH lookup for an executable name. Empty PATH entries are ignored. */
int datamunge_process_on_path(const char* name);

/** @brief Creates a POSIX temporary file from a mutable template and writes its initial contents.
 *  @param path Template with six X characters immediately before the suffix. Replaced in place.
 *  @param suffix Number of bytes after the X characters.
 *  @param contents Initial file bytes. Empty leaves an empty file.
 *  @return DATAMUNGE_OK, an I/O error, or DATAMUNGE_UNSUPPORTED.
 */
datamunge_status datamunge_process_temp_file(char* path, int suffix, datamunge_text contents);

/** @brief Runs a POSIX program without a shell and captures the bounded tail of combined output.
 *  @param argv NULL-terminated arguments. The first argument is the executable on PATH.
 *  @param tail Writable output storage, with room for @p capacity bytes.
 *  @param capacity Maximum byte count to capture.
 *  @param size Receives the number of captured bytes.
 *  @param code Receives zero on successful exit, or one after failure to start or complete.
 *  @return DATAMUNGE_OK when the process outcome was recorded, or a setup error.
 */
datamunge_status datamunge_process_capture_tail(char* const* argv, char* tail, size_t capacity,
    size_t* size, int* code);

#endif
