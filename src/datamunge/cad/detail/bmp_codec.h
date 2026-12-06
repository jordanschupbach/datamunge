/** @file bmp_codec.h
 *  @brief Private in-memory BMP decoder producing RGBA8 for CAD.
 */
#ifndef DATAMUNGE_CAD_DETAIL_BMP_CODEC_H
#define DATAMUNGE_CAD_DETAIL_BMP_CODEC_H

#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Decodes a 16-, 24-, or 32-bit BI_RGB or BI_BITFIELDS BMP.
 *
 *  Outputs tightly packed, top-to-bottom RGBA8. Alpha is set to 255 when
 *  the bitmap lacks an alpha mask. The output parameters are written only
 *  on success.
 *  @param data Borrowed BMP file contents.
 *  @param size Number of available bytes.
 *  @param width Receives the image width.
 *  @param height Receives the positive image height.
 *  @param pixels Receives the decoded buffer. Release it with the allocator's
 *                matching free function, or datamunge_free() when @p allocate is NULL.
 *  @param allocate Optional allocation function, or NULL to use datamunge_alloc().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing storage,
 *          DATAMUNGE_RUNTIME_ERROR for malformed or unsupported BMP data,
 *          DATAMUNGE_LENGTH_ERROR if the decoded size overflows, or DATAMUNGE_NO_MEMORY.
 *  @see C++: bmp_codec.hpp
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_bmp_decode(const unsigned char* data, size_t size,
    int* width, int* height, unsigned char** pixels, void* (*allocate)(size_t));

DATAMUNGE_C_END

#endif
