/** @file jpeg_codec.h
 *  @brief Private CAD JPEG decoding and baseline encoding.
 */
#ifndef DATAMUNGE_CAD_DETAIL_JPEG_CODEC_H
#define DATAMUNGE_CAD_DETAIL_JPEG_CODEC_H

#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Decodes sequential or progressive Huffman JPEG to opaque RGBA8.
 *
 *  Accepts 8-bit grayscale and YCbCr, with the CAD codec's floating-point
 *  IDCT and nearest-neighbor chroma upsampling.
 *  @param data Borrowed JPEG bytes.
 *  @param size Number of readable bytes.
 *  @param width Receives width on success.
 *  @param height Receives height on success.
 *  @param pixels Receives tightly packed row-major RGBA8 on success. Release
 *                with datamunge_free() or the supplied allocator's matching free.
 *  @param allocate Optional allocator, or NULL to use datamunge_alloc().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing storage,
 *          DATAMUNGE_RUNTIME_ERROR for malformed or unsupported JPEG data,
 *          DATAMUNGE_LENGTH_ERROR for excessive dimensions, or DATAMUNGE_NO_MEMORY.
 *  @see C++: jpeg_codec.hpp
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_jpeg_decode(const unsigned char* data, size_t size,
    int* width, int* height, unsigned char** pixels, void* (*allocate)(size_t));

/** @brief Encodes a baseline 8-bit JFIF image using the CAD quantization and Huffman tables.
 *  @param width Width in pixels, from 1 to 65535.
 *  @param height Height in pixels, from 1 to 65535.
 *  @param channels Number of bytes per pixel (1 gray, 3 RGB, 4 RGBA).
 *  @param pixels Borrowed pixel bytes. The alpha byte of RGBA input is ignored.
 *  @param stride Nonnegative byte distance between row starts.
 *  @param quality Quantization quality, clamped to [1, 100].
 *  @param out Receives JFIF bytes on success. Release with datamunge_free().
 *  @param size Receives the number of bytes on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_jpeg_encode(int width, int height, int channels,
    const unsigned char* pixels, int stride, int quality, char** out, size_t* size);

DATAMUNGE_C_END

#endif
