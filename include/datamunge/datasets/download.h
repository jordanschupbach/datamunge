/** @file download.h
 *  @brief Verified native dataset downloads and cache management.
 *  C++: datamunge/datasets/download.hpp. */
#ifndef DATAMUNGE_DATASETS_DOWNLOAD_H
#define DATAMUNGE_DATASETS_DOWNLOAD_H

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

DATAMUNGE_C_BEGIN

/** @brief Download one file into the local cache, or reuse an existing regular file.
 *
 *  Local file URLs are copied directly. HTTP(S) uses curl from PATH without
 *  a shell. DATAMUNGE_DATA_OFFLINE=1 rejects cache misses. A transferred file
 *  is staged and checked before publication.
 *  @param url NUL-terminated local file or HTTP(S) URL.
 *  @param destination NUL-terminated local file path, with parents created if needed.
 *  @param md5 Expected lowercase MD5, or an empty view to omit verification.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR for an offline
 *          miss, rejected URL, failed transfer or checksum mismatch, DATAMUNGE_IO_ERROR
 *          for filesystem failure, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  datamunge_status status = datamunge_datasets_download_file(
 *      "file:///tmp/source.csv", "cache/source.csv", datamunge_text_of(""));
 *  @endcode
 *  @see datamunge_datasets_fetch() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_download_file(
    const char* url, const char* destination, datamunge_text md5);

/** @brief Resolve the conventional download cache path without creating it.
 *  @param out Receives a NUL-terminated path on success, released with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  char* path = NULL;
 *  if (datamunge_datasets_data_home(&path) == DATAMUNGE_OK) datamunge_free(path);
 *  @endcode
 *  @see datamunge_datasets_fetch() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_data_home(char** out);

/** @brief List sorted canonical names accepted by the download cache.
 *  @param names Receives an allocated array of borrowed static names. Release the array
 *               with datamunge_free() and do not release its entries.
 *  @param count Receives the array length.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const char** names = NULL;
 *  size_t count = 0;
 *  if (datamunge_datasets_downloadable(&names, &count) == DATAMUNGE_OK) datamunge_free(names);
 *  @endcode
 *  @see datamunge_datasets_fetch() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_downloadable(const char*** names, size_t* count);

/** @brief Materialize the built-in dataset cache entry and return its path.
 *
 *  Uses the same pinned inputs and cache layout as the C++ API. Honors
 *  DATAMUNGE_DATA_DIR, DATAMUNGE_DATA_MIRROR, and DATAMUNGE_DATA_OFFLINE.
 *  @param name NUL-terminated canonical name or UCI alias.
 *  @param directory NUL-terminated cache directory. An empty string selects the default.
 *  @param out Receives an owned NUL-terminated path, released with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an unknown name, DATAMUNGE_IO_ERROR
 *          for local I/O errors, DATAMUNGE_RUNTIME_ERROR for missing, changed or malformed
 *          data or a failed download, and DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  char* path = NULL;
 *  if (datamunge_datasets_fetch("diamonds", "cache/diamonds", &path) == DATAMUNGE_OK)
 *    datamunge_free(path);
 *  @endcode
 *  @see datamunge_datasets_downloadable() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_fetch(const char* name, const char* directory, char** out);

DATAMUNGE_C_END
#endif
