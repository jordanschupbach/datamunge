/** @file zlib_codec.h
 *  @brief The library's own DEFLATE (RFC 1951) and zlib (RFC 1950) codec: inflate of stored,
 *         fixed- and dynamic-Huffman blocks, and a deterministic deflate encoder (LZ77 hash
 *         chains over a 32 KiB window, zlib-style level tuning, lazy matching, per block the
 *         smallest of stored / fixed / dynamic).
 *
 *  Inputs are byte buffers (a buffer may be NULL when its size is 0). Decompressors either
 *  fill a caller buffer of exactly the expected decompressed size (the sized forms) or return
 *  a library-allocated buffer bounded by an explicit output limit (the `_limited` forms).
 *  Compressors return a library-allocated buffer. Library buffers are released with
 *  datamunge_free().
 *
 *  Every format violation is DATAMUNGE_RUNTIME_ERROR with one of these messages:
 *  "zlib_decompress: unexpected end of compressed data", "zlib_decompress: invalid Huffman
 *  code", "zlib_decompress: invalid Huffman code length", "zlib_decompress: invalid length
 *  symbol", "zlib_decompress: invalid distance symbol", "zlib_decompress: back-reference points
 *  before the start of the output", "zlib_decompress: corrupt stored block (LEN/NLEN mismatch)",
 *  "zlib_decompress: repeat code with no previous length", "zlib_decompress: invalid
 *  code-length symbol", "zlib_decompress: code-length sequence overran the declared table
 *  sizes", "deflate_decompress: reserved (invalid) block type"; for the zlib wrapper also
 *  "zlib_decompress: input too short to be a valid zlib stream", "zlib_decompress: unsupported
 *  compression method (only DEFLATE/method 8 is supported)", "zlib_decompress: invalid zlib
 *  header checksum", "zlib_decompress: preset dictionaries are not supported" and
 *  "zlib_decompress: Adler-32 checksum mismatch (corrupt data)". A sized decompressor reports
 *  "deflate_decompress: decompressed size does not match the expected size" (also as soon as
 *  the output would pass the expected size); a limited one reports "deflate_decompress:
 *  decompressed output exceeds max_output". Allocation failure is DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/image/detail/zlib_codec.hpp (image::detail::zlib_decompress,
 *  deflate_decompress, deflate_compress, zlib_compress) wraps this API.
 */
#ifndef DATAMUNGE_IMAGE_ZLIB_CODEC_H
#define DATAMUNGE_IMAGE_ZLIB_CODEC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Default output cap of the limited decompressors (1 GiB): a guard against
 *         decompression bombs. */
#define DATAMUNGE_IMAGE_DEFAULT_MAX_INFLATE_OUTPUT ((size_t)1 << 30)

/** @brief Decompresses a zlib stream (2-byte header, raw DEFLATE, big-endian Adler-32 trailer)
 *         into exactly @p expected_size bytes at @p out.
 *
 *  Checks, in order: the header, the DEFLATE stream (output past @p expected_size is a size
 *  mismatch), the Adler-32 trailer, then the decompressed size.
 *  @param data Compressed bytes.  @param size Their count.
 *  @param out Receives the decompressed bytes (room for @p expected_size; contents unspecified
 *             on error).  @param expected_size The exact decompressed size.
 *  @return DATAMUNGE_OK or DATAMUNGE_RUNTIME_ERROR (see the file comment). */
DATAMUNGE_C_API datamunge_status datamunge_image_zlib_decompress(const unsigned char* data, size_t size,
                                                                 unsigned char* out, size_t expected_size);

/** @brief Decompresses a zlib stream of unknown decompressed size into a library-allocated
 *         buffer of at most @p max_output bytes.
 *  @param data Compressed bytes.  @param size Their count.
 *  @param max_output Output limit (e.g. DATAMUNGE_IMAGE_DEFAULT_MAX_INFLATE_OUTPUT).
 *  @param out Receives the buffer (non-NULL on success; free with datamunge_free()).
 *  @param out_size Receives its size.
 *  @return DATAMUNGE_OK, DATAMUNGE_RUNTIME_ERROR (see the file comment) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_image_zlib_decompress_limited(const unsigned char* data, size_t size,
                                                                         size_t max_output, unsigned char** out,
                                                                         size_t* out_size);

/** @brief Decompresses a raw DEFLATE stream (no zlib header or trailer; the payload of gzip
 *         members and ZIP method-8 entries) into exactly @p expected_size bytes at @p out.
 *         Bytes after the final block are ignored.
 *  @param data Compressed bytes.  @param size Their count.
 *  @param out Receives the decompressed bytes (room for @p expected_size).
 *  @param expected_size The exact decompressed size.
 *  @return DATAMUNGE_OK or DATAMUNGE_RUNTIME_ERROR (see the file comment). */
DATAMUNGE_C_API datamunge_status datamunge_image_deflate_decompress(const unsigned char* data, size_t size,
                                                                    unsigned char* out, size_t expected_size);

/** @brief Decompresses a raw DEFLATE stream of unknown decompressed size into a
 *         library-allocated buffer of at most @p max_output bytes. Bytes after the final block
 *         are ignored.
 *  @param data Compressed bytes.  @param size Their count.  @param max_output Output limit.
 *  @param out Receives the buffer (non-NULL on success; free with datamunge_free()).
 *  @param out_size Receives its size.
 *  @return DATAMUNGE_OK, DATAMUNGE_RUNTIME_ERROR (see the file comment) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_image_deflate_decompress_limited(const unsigned char* data, size_t size,
                                                                            size_t max_output, unsigned char** out,
                                                                            size_t* out_size);

/** @brief Compresses @p data into a raw DEFLATE stream. The output is deterministic.
 *  @param data Bytes to compress.  @param size Their count.
 *  @param level 0 = stored blocks only, 1..9 trade speed for ratio as in zlib, -1 = 6.
 *  @param out Receives the buffer (non-NULL on success; free with datamunge_free()).
 *  @param out_size Receives its size.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("zlib_compress: level must be in -1..9") or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_image_deflate_compress(const unsigned char* data, size_t size, int level,
                                                                  unsigned char** out, size_t* out_size);

/** @brief Compresses @p data into a zlib stream: header 0x78 plus a FLG byte carrying the
 *         level hint, the datamunge_image_deflate_compress() payload, then the big-endian
 *         Adler-32 of @p data.
 *  @param data Bytes to compress.  @param size Their count.  @param level As for
 *         datamunge_image_deflate_compress().
 *  @param out Receives the buffer (non-NULL on success; free with datamunge_free()).
 *  @param out_size Receives its size.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("zlib_compress: level must be in -1..9") or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_image_zlib_compress(const unsigned char* data, size_t size, int level,
                                                               unsigned char** out, size_t* out_size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_IMAGE_ZLIB_CODEC_H */
