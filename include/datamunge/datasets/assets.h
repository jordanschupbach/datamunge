/** @file assets.h
 *  @brief Native streaming fingerprints and extraction for local dataset files. */
#ifndef DATAMUNGE_DATASETS_ASSETS_H
#define DATAMUNGE_DATASETS_ASSETS_H

#include <datamunge/base/text.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Compute a regular file's lowercase SHA-256 or MD5 in bounded memory.
 *  @param path NUL-terminated path in the platform's narrow encoding.
 *  @param algorithm Exact name "sha256" or "md5".
 *  @param out Receives the hexadecimal digest and terminator, using at most 65 bytes.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an invalid algorithm or argument,
 *          DATAMUNGE_IO_ERROR for an unreadable file, or DATAMUNGE_LENGTH_ERROR.
 *  @par Example
 *  @code
 *  char hex[65];
 *  if (datamunge_datasets_file_digest("cache/cora.content", datamunge_text_of("sha256"), hex) == DATAMUNGE_OK) {
 *    // hex contains 64 lowercase digits.
 *  }
 *  @endcode
 *  @see datamunge_datasets_verify_asset() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_file_digest(
    const char* path, datamunge_text algorithm, char out[65]);

/** @brief Verify a local file against its expected digest and optional byte count.
 *  @param path NUL-terminated path in the platform's narrow encoding.
 *  @param digest Exactly 64 lowercase hex digits for SHA-256 or 32 for MD5.
 *  @param bytes Exact byte count, or zero to check only the digest.
 *  @return The statuses of datamunge_datasets_file_digest(), or DATAMUNGE_RUNTIME_ERROR
 *          for a fingerprint mismatch.
 *  @see datamunge_datasets_file_digest() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_verify_asset(
    const char* path, datamunge_text digest, uint64_t bytes);

/** @brief Transfer an asset into a private local staging file.
 *  @param url Original or mirror URL, NUL-terminated and borrowed for the call.
 *  @param path NUL-terminated staging path. Write and close a regular file here.
 *  @param context Caller-supplied state.
 *  @return DATAMUNGE_OK on success or an error recorded with datamunge_error(). */
typedef datamunge_status (*datamunge_datasets_AssetTransfer)(const char* url, const char* path, void* context);

/** @brief Reuse a verified local asset or stage, verify and publish a transfer.
 *
 *  Honors DATAMUNGE_DATA_OFFLINE=1 and, for nonempty dataset names,
 *  DATAMUNGE_DATA_MIRROR/<dataset>/<destination basename>. Existing assets are
 *  checked in place. A transfer error or a fingerprint mismatch leaves no
 *  incomplete asset at the destination.
 *  @param url NUL-terminated source URL given to the transfer callback.
 *  @param destination NUL-terminated local filename. Missing parents are created.
 *  @param digest Lowercase SHA-256 or MD5 digest.
 *  @param bytes Expected size, or zero to check only the digest.
 *  @param dataset Optional single-component mirror dataset name.
 *  @param transfer Optional caller transport. NULL uses the native file and HTTP(S) downloader.
 *  @param context Borrowed state for the transfer callback.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR for an
 *          offline cache miss or fingerprint mismatch, DATAMUNGE_IO_ERROR for a
 *          filesystem failure, DATAMUNGE_NO_MEMORY, or a transfer failure.
 *  @par Example
 *  @code
 *  datamunge_text sha = datamunge_text_of(
 *      "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
 *  datamunge_status status = datamunge_datasets_fetch_asset(
 *      "file:///tmp/empty.bin", "/tmp/empty.bin", sha, 0, datamunge_text_of(""), NULL, NULL);
 *  @endcode
 *  @see datamunge_datasets_verify_asset(), C++: assets.hpp */
DATAMUNGE_C_API datamunge_status datamunge_datasets_fetch_asset(
    const char* url, const char* destination, datamunge_text digest, uint64_t bytes,
    datamunge_text dataset, datamunge_datasets_AssetTransfer transfer, void* context);

/** @brief Extract selected regular ZIP or tar members to a local directory.
 *
 *  ZIP64 and gzip-compressed tar are supported. Expansion is streamed and each file
 *  is staged before publication. Existing destination symlinks, unsafe archive names
 *  and matching links or special entries are rejected. Files published before a later
 *  failure remain in place. Callers must coordinate changes to the destination tree.
 *  @param archive NUL-terminated local archive path in the platform's narrow encoding.
 *  @param directory NUL-terminated local destination, created if needed.
 *  @param members Borrowed exact member names. NULL is allowed when count is zero.
 *  @param count Number of requested names. Zero extracts all regular entries.
 *  @param max_bytes Maximum cumulative expanded bytes, including a literal zero limit.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for unsafe paths or invalid entries,
 *          DATAMUNGE_RUNTIME_ERROR for bad archives, missing names or expansion limits,
 *          DATAMUNGE_IO_ERROR for destination I/O failures, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  datamunge_text member = datamunge_text_of("pkg/data.bin");
 *  datamunge_status status = datamunge_datasets_extract_archive(
 *      "cache/source.tar.gz", "cache/extracted", &member, 1, 1048576);
 *  @endcode
 *  @par References
 *  - PKWARE APPNOTE.TXT (ZIP), POSIX pax (ustar), and RFC 1951 and 1952 (DEFLATE and gzip).
 *  @see C++: assets.hpp */
DATAMUNGE_C_API datamunge_status datamunge_datasets_extract_archive(
    const char* archive, const char* directory, const datamunge_text* members,
    size_t count, uint64_t max_bytes);

DATAMUNGE_C_END
#endif
