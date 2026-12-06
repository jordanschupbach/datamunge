/** @file download_impl.h
 *  @brief Shared native downloader and filesystem-error adapters. */
#ifndef DATAMUNGE_DATASETS_DOWNLOAD_IMPL_H
#define DATAMUNGE_DATASETS_DOWNLOAD_IMPL_H

#include <datamunge/datasets/download.h>
#include "assets_impl.h"

DATAMUNGE_C_BEGIN

/** @brief Transfer a URL into an already staged path.
 *  @param url NUL-terminated source.
 *  @param file NUL-terminated destination.
 *  @param max_bytes Transfer size limit, or zero for no limit.
 *  @return DATAMUNGE_OK or an allocation, transfer or input error. */
datamunge_status datamunge_datasets_transfer(const char* url, const char* file, size_t max_bytes);

/** @brief Wrap datamunge_datasets_download_file() with optional filesystem error translation.
 *  @param url Source URL.
 *  @param destination Final local path.
 *  @param md5 Optional digest.
 *  @param report Callback for failed filesystem operations, or NULL.
 *  @return The statuses of datamunge_datasets_download_file() or the adapter. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_download_file_with_errors(
    const char* url, const char* destination, datamunge_text md5, datamunge_datasets_AssetFsError report);

/** @brief Wrap datamunge_datasets_fetch() with optional filesystem error translation.
 *  @param name Dataset name or alias.
 *  @param directory Cache directory, or empty for the default.
 *  @param out Receives an allocated path on success.
 *  @param report Callback for failed filesystem operations, or NULL.
 *  @return The statuses of datamunge_datasets_fetch() or the adapter. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_fetch_with_errors(
    const char* name, const char* directory, char** out, datamunge_datasets_AssetFsError report);

/** @brief Prepare the original karate archive in the supplied cache directory.
 *  @param directory Nonempty local cache path.
 *  @param out Receives an owning absolute path on success.
 *  @param report Optional filesystem error adapter.
 *  @return DATAMUNGE_OK or a verification, transfer or filesystem error. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_fetch_karate_cache(
    const char* directory, char** out, datamunge_datasets_AssetFsError report);

DATAMUNGE_C_END
#endif
