/** @file deflate.h
 *  @brief Private raw and zlib-wrapped DEFLATE codec for CAD and plot images.
 *
 *  The encoder emits one fixed-Huffman block. The decoder reads stored, fixed and dynamic
 *  blocks and retains the prefix produced by a malformed stream for legacy CAD callers.
 *  Oversubscribed Huffman tables are rejected before any symbols are decoded from them.
 *  The C++ adapter is in deflate.hpp.
 */
#ifndef DATAMUNGE_CAD_DETAIL_DEFLATE_H
#define DATAMUNGE_CAD_DETAIL_DEFLATE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>

#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Library-allocated byte buffer. Free its data with datamunge_free(), including on errors. */
typedef struct datamunge_cad_DeflateBuffer {
  unsigned char* data; /**< Bytes, or NULL when no storage was allocated. */
  size_t size;         /**< Number of bytes produced. */
} datamunge_cad_DeflateBuffer;

/** @brief Encodes a single fixed-Huffman raw DEFLATE block.
 *  @param data Input bytes, NULL allowed for empty input.
 *  @param size Number of input bytes.
 *  @param out Receives the block, or an empty buffer on failure. Must not own storage on entry.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code
 *  const unsigned char input[] = {'C', 'A', 'D'};
 *  datamunge_cad_DeflateBuffer result;
 *  if (datamunge_cad_deflate_raw(input, sizeof(input), &result) == DATAMUNGE_OK)
 *    datamunge_free(result.data);
 *  @endcode
 *  @see datamunge_cad_deflate_zlib()
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_deflate_raw(const unsigned char* data, size_t size,
    datamunge_cad_DeflateBuffer* out);

/** @brief Encodes a fixed-Huffman block with a zlib header and Adler-32 trailer.
 *  @param data Input bytes, NULL allowed for empty input.
 *  @param size Number of input bytes.
 *  @param out Receives the zlib stream, or an empty buffer on failure. Must not own storage on entry.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_INVALID_ARGUMENT.
 *  @see datamunge_cad_deflate_raw()
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_deflate_zlib(const unsigned char* data, size_t size,
    datamunge_cad_DeflateBuffer* out);

/** @brief Decodes the first raw DEFLATE stream in a byte buffer.
 *  @param data Compressed bytes, NULL allowed for empty input.
 *  @param size Number of available bytes.
 *  @param max_output Maximum decoded byte count.
 *  @param out Receives the decoded data, including any recovered prefix on error.
 *             Must not own storage on entry.
 *  @param consumed If non-NULL, receives the compressed stream length rounded to a whole byte
 *                  on success, or zero on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_RUNTIME_ERROR for an invalid or incomplete stream,
 *          DATAMUNGE_LENGTH_ERROR for an output larger than max_output, DATAMUNGE_NO_MEMORY,
 *          or DATAMUNGE_INVALID_ARGUMENT for missing input or output storage.
 *  @see datamunge_cad_inflate_zlib()
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_inflate_raw(const unsigned char* data, size_t size,
    size_t max_output, datamunge_cad_DeflateBuffer* out, size_t* consumed);

/** @brief Decodes the first zlib stream in a byte buffer using CAD framing rules.
 *
 *  Preset dictionaries are rejected. The optional Adler-32 is checked immediately after
 *  the compressed stream. Extra bytes after the trailer and a missing or partial trailer
 *  are accepted. For compatibility, the header check bits are ignored.
 *  @param data Compressed bytes, NULL allowed for empty input.
 *  @param size Number of available bytes.
 *  @param max_output Maximum decoded byte count.
 *  @param out Receives the decoded data, including any recovered prefix on error.
 *             Must not own storage on entry.
 *  @return As for datamunge_cad_inflate_raw(). An invalid zlib header returns
 *          DATAMUNGE_INVALID_ARGUMENT before decoding begins.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_inflate_zlib(const unsigned char* data, size_t size,
    size_t max_output, datamunge_cad_DeflateBuffer* out);

DATAMUNGE_C_END
#endif
