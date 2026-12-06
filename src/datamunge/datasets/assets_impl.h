/** @file assets_impl.h
 *  @brief Shared name validation and filesystem diagnostics for dataset assets. */
#ifndef DATAMUNGE_DATASETS_ASSETS_IMPL_H
#define DATAMUNGE_DATASETS_ASSETS_IMPL_H

#include <datamunge/datasets/assets.h>
#include <stdbool.h>
#include <stdio.h>
#include "staging.h"

DATAMUNGE_C_BEGIN

/** @brief Validate the fingerprint and optional single-component mirror directory name.
 *  @param digest Exact lowercase MD5 or SHA-256 digits.
 *  @param dataset Borrowed mirror directory name, or empty.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_validate_asset_request(
    datamunge_text digest, datamunge_text dataset);

/** @brief Reject absolute paths, platform-specific separators, and parent components.
 *  @param name Exact requested or decoded archive member name.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_validate_archive_path(datamunge_text name);

/** @brief Preserve the native filesystem diagnostic for a dataset asset adapter.
 *  @param operation NUL-terminated filesystem operation.
 *  @param first First native narrow path.
 *  @param second Second path for rename, otherwise NULL.
 *  @param code System error code (errno or Win32).
 *  @return Status to return to the caller. */
typedef datamunge_status (*datamunge_datasets_AssetFsError)(
    const char* operation, const char* first, const char* second, int code);

/** @brief Extract an archive with optional translation of filesystem failures.
 *  @param archive Local archive path.
 *  @param directory Local destination path.
 *  @param members Borrowed exact member names.
 *  @param count Number of names, or zero to extract all members.
 *  @param max_bytes Cumulative expansion limit in bytes.
 *  @param report Optional adapter for failed filesystem operations.
 *  @return The statuses of datamunge_datasets_extract_archive() or the adapter. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_extract_archive_with_errors(
    const char* archive, const char* directory, const datamunge_text* members, size_t count,
    uint64_t max_bytes, datamunge_datasets_AssetFsError report);

/** @brief Fetch a verified asset with optional translation of filesystem failures.
 *  @param url NUL-terminated source URL.
 *  @param destination Local file path.
 *  @param digest Expected lowercase digest.
 *  @param bytes Expected size, or zero to check only the digest.
 *  @param dataset Optional mirror dataset name.
 *  @param transfer Transport to call on a cache miss.
 *  @param context Borrowed transfer state.
 *  @param report Optional adapter for failed filesystem operations.
 *  @return The statuses of datamunge_datasets_fetch_asset() or the adapter. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_fetch_asset_with_errors(
    const char* url, const char* destination, datamunge_text digest, uint64_t bytes, datamunge_text dataset,
    datamunge_datasets_AssetTransfer transfer, void* context, datamunge_datasets_AssetFsError report);

/** @brief Borrow the final component of a native path. */
const char* datamunge_datasets_path_basename(const char* path);

/** @brief Append a component to a native parent, writing an allocated path. */
datamunge_status datamunge_datasets_join_path(const char* parent, datamunge_text name, char** out);

/** @brief Allocate an absolute path without following links. */
datamunge_status datamunge_datasets_absolute_path(
    const char* path, char** out, datamunge_datasets_AssetFsError report);

/** @brief Check whether a path exists, following links. */
datamunge_status datamunge_datasets_path_exists(
    const char* path, bool* exists, datamunge_datasets_AssetFsError report);

/** @brief Check whether a path denotes a regular file, following links. */
datamunge_status datamunge_datasets_is_regular(
    const char* path, bool* regular, datamunge_datasets_AssetFsError report);

/** @brief Open a regular file and report the length of the same descriptor. */
FILE* datamunge_datasets_open_regular(const char* path, uint64_t* size);

/** @brief Read an exact byte range from an open FILE supplied through context. */
datamunge_status datamunge_datasets_read_file_at(void* context, uint64_t offset, unsigned char* out, size_t size);

/** @brief Create a download stage below a directory, including any missing parents.
 *  @param directory Parent of the staging directory.
 *  @param leaf Relative component, empty to receive the staging directory itself.
 *  @param stage Receives the owned handle, which callers release even on failure.
 *  @param path Receives the allocated path on success.
 *  @param report Optional filesystem error adapter.
 *  @return DATAMUNGE_OK or a filesystem or allocation error. */
datamunge_status datamunge_datasets_download_stage(
    const char* directory, const char* leaf, datamunge_datasets_Staging** stage, char** path,
    datamunge_datasets_AssetFsError report);

/** @brief Publish a staged dataset file, reusing any preexisting regular file. */
datamunge_status datamunge_datasets_publish_cached(
    const char* from, const char* to, datamunge_datasets_AssetFsError report);

/** @brief Rename a prepared file over its destination on the same filesystem.
 *  @param temp Complete staged file.
 *  @param target Destination path.
 *  @param report Optional filesystem error adapter.
 *  @return DATAMUNGE_OK or an I/O error. */
datamunge_status datamunge_datasets_replace_file(
    const char* temp, const char* target, datamunge_datasets_AssetFsError report);

DATAMUNGE_C_END
#endif
