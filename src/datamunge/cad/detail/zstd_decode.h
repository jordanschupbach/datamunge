/** @file zstd_decode.h
 *  @brief Private Zstandard decoder for CAD binary assets.
 *  @see https://www.rfc-editor.org/rfc/rfc8878.html
 */
#ifndef DATAMUNGE_CAD_DETAIL_ZSTD_DECODE_H
#define DATAMUNGE_CAD_DETAIL_ZSTD_DECODE_H

#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Growable output storage with a separately tracked decoded length. */
typedef struct datamunge_cad_ZstdBuffer {
  unsigned char* data; /**< Writable bytes, or NULL when capacity is zero. */
  size_t size;         /**< Bytes already present. */
  size_t capacity;     /**< Allocated writable bytes. */
} datamunge_cad_ZstdBuffer;

/** @brief Grows output storage while preserving previously written bytes.
 *  @param context Opaque caller state.
 *  @param capacity Requested writable capacity in bytes.
 *  @param data Receives a new pointer on success. On failure, existing bytes must remain readable.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY, or the caller's failure status.
 */
typedef datamunge_status (*datamunge_cad_ZstdGrow)(void* context, size_t capacity, unsigned char** data);

/** @brief Tests for a standard or skippable Zstandard frame magic.
 *  @param data Borrowed input bytes.
 *  @param size Number of readable bytes.
 *  @return Nonzero if there is a recognized frame prefix.
 */
DATAMUNGE_C_API int datamunge_cad_zstd_matches(const unsigned char* data, size_t size);

/** @brief Computes XXH64 without copying the input.
 *  @param data Borrowed bytes, or NULL for an empty input.
 *  @param size Number of readable bytes.
 *  @param seed Initial hash seed.
 *  @return The 64-bit hash.
 */
DATAMUNGE_C_API uint64_t datamunge_cad_zstd_xxh64(const unsigned char* data, size_t size, uint64_t seed);

/** @brief Appends all decoded frames, retaining bytes produced before an error.
 *  Skips skippable frames and verifies the optional content checksum.
 *  @param data Borrowed compressed input that does not overlap output storage.
 *  @param size Number of readable input bytes.
 *  @param max_output Total output limit including existing bytes, or zero for unlimited output.
 *  @param out Output buffer. Zero-initialize a new buffer. Its bytes are owned by
 *             the caller and released with datamunge_free(), including on error.
 *  @return DATAMUNGE_OK, DATAMUNGE_RUNTIME_ERROR for malformed or unsupported streams,
 *          DATAMUNGE_LENGTH_ERROR when the output limit is reached, DATAMUNGE_NO_MEMORY,
 *          or DATAMUNGE_INVALID_ARGUMENT for an invalid buffer.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_zstd_decompress(
    const unsigned char* data, size_t size, size_t max_output, datamunge_cad_ZstdBuffer* out);

/** @brief Decodes with caller-managed output capacity and the same semantics as zstd_decompress().
 *  @param data Borrowed compressed input that does not overlap output storage.
 *  @param size Number of readable input bytes.
 *  @param max_output Total output limit including existing bytes, or zero for unlimited output.
 *  @param out Output buffer whose storage is managed by the caller.
 *  @param grow Callback that supplies larger writable storage on demand.
 *  @param context Opaque state passed to the growth callback.
 *  @return The decompression status or a growth callback error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_zstd_decompress_into(
    const unsigned char* data, size_t size, size_t max_output, datamunge_cad_ZstdBuffer* out,
    datamunge_cad_ZstdGrow grow, void* context);

DATAMUNGE_C_END

#endif
