/** @file file.h
 *  @brief Private platform file access for UTF-8 paths.
 */
#ifndef DATAMUNGE_PLATFORM_FILE_H
#define DATAMUNGE_PLATFORM_FILE_H

#include <datamunge/base/text.h>
#include <stdio.h>

/** @brief Opens a UTF-8 path for binary writing and replaces any previous contents.
 *  @param path Borrowed pathname bytes without embedded NUL.
 *  @param out Receives a stream owned by the caller, or NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_IO_ERROR if the path cannot be opened,
 *          DATAMUNGE_LENGTH_ERROR for an unrepresentable path, or DATAMUNGE_NO_MEMORY.
 */
datamunge_status datamunge_file_open_write(datamunge_text path, FILE** out);

/** @brief Reads a complete file using a native narrow path, including streams without a size.
 *  @param path NUL-terminated path to open in binary mode.
 *  @param who Prefix for diagnostic messages.
 *  @param data Receives bytes allocated by datamunge_alloc(), or NULL on error.
 *  @param size Receives the number of bytes, or zero on error.
 *  @return DATAMUNGE_OK, DATAMUNGE_RUNTIME_ERROR if opening fails, DATAMUNGE_IO_ERROR if
 *          reading fails, or DATAMUNGE_NO_MEMORY.
 */
datamunge_status datamunge_file_read_all(const char* path, const char* who,
                                        unsigned char** data, size_t* size);

#endif
