/** @file png_codec.h
 *  @brief Private CAD PNG decoding, encoding, and APNG scanline compression.
 */
#ifndef DATAMUNGE_CAD_DETAIL_PNG_CODEC_H
#define DATAMUNGE_CAD_DETAIL_PNG_CODEC_H

#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Library-allocated encoded PNG bytes, released with datamunge_free(). */
typedef struct datamunge_cad_PngBuffer {
  unsigned char* data; /**< Encoded bytes. */
  size_t size;         /**< Number of bytes. */
} datamunge_cad_PngBuffer;

/** @brief Decodes non-interlaced PNG bytes to tightly packed, row-major RGBA8.
 *
 *  Handles grayscale, truecolor, indexed, and alpha-bearing color types;
 *  1-, 2-, 4-, 8-, and 16-bit samples; palette and sample transparency; and
 *  multiple IDAT chunks. As in the original CAD decoder, chunk CRCs are
 *  ignored and surplus inflated bytes are ignored.
 *  @param data Borrowed PNG bytes.
 *  @param size Number of available bytes.
 *  @param width Receives the image width on success.
 *  @param height Receives the image height on success.
 *  @param pixels Receives decoded storage on success. Release it with
 *                datamunge_free() or the supplied allocator's matching free function.
 *  @param allocate Optional allocator, or NULL to use datamunge_alloc().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR on malformed or
 *          unsupported input, DATAMUNGE_LENGTH_ERROR if a size overflows, or DATAMUNGE_NO_MEMORY.
 *  @see C++: png_codec.hpp
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_png_decode(const unsigned char* data, size_t size,
    int* width, int* height, unsigned char** pixels, void* (*allocate)(size_t));

/** @brief Encodes an 8-bit, non-interlaced PNG using adaptive scanline filters.
 *  @param width Image width in pixels.
 *  @param height Image height in pixels.
 *  @param channels Channel count (1 gray, 2 gray-alpha, 3 RGB, or 4 RGBA).
 *  @param pixels Borrowed input with width times channels readable bytes per row.
 *  @param stride Nonnegative byte distance between successive row starts.
 *  @param out Receives PNG bytes on success. Must not own storage on entry.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY.
 *  @see datamunge_cad_png_encode_data()
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_png_encode(int width, int height, int channels,
    const unsigned char* pixels, int stride, datamunge_cad_PngBuffer* out);

/** @brief Compresses filtered scanlines into the zlib payload shared by PNG and APNG.
 *  @param width Image width in pixels.
 *  @param height Image height in pixels.
 *  @param channels Channel count (1 gray, 2 gray-alpha, 3 RGB, or 4 RGBA).
 *  @param pixels Borrowed input with width times channels readable bytes per row.
 *  @param stride Nonnegative byte distance between successive row starts.
 *  @param out Receives compressed scanlines on success. Must not own storage on entry.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY.
 *  @see datamunge_cad_png_encode()
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_png_encode_data(int width, int height, int channels,
    const unsigned char* pixels, int stride, datamunge_cad_PngBuffer* out);

DATAMUNGE_C_END

#endif
