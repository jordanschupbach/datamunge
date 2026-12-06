/** @file gif_codec.h
 *  @brief Private in-memory GIF decoder producing RGBA8 for CAD.
 */
#ifndef DATAMUNGE_CAD_DETAIL_GIF_CODEC_H
#define DATAMUNGE_CAD_DETAIL_GIF_CODEC_H

#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Composites the first GIF image onto its logical screen.
 *
 *  Outputs tightly packed, top-to-bottom RGBA8, honoring the local or global
 *  palette, image offsets, interlace order, and graphic-control transparency.
 *  The output parameters are written only on success.
 *  @param data Borrowed GIF bytes, which must stay unchanged until the call returns.
 *  @param size Number of available bytes.
 *  @param width Receives the logical screen width.
 *  @param height Receives the logical screen height.
 *  @param pixels Receives the decoded buffer. Release it with the allocator's
 *                matching free function, or datamunge_free() when @p allocate is NULL.
 *  @param allocate Optional allocation function, or NULL to use datamunge_alloc().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing storage,
 *          DATAMUNGE_RUNTIME_ERROR for malformed or unsupported GIF data,
 *          DATAMUNGE_LENGTH_ERROR if the output size overflows, or DATAMUNGE_NO_MEMORY.
 *  @see C++: gif_codec.hpp
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_gif_decode(const unsigned char* data, size_t size,
    int* width, int* height, unsigned char** pixels, void* (*allocate)(size_t));

DATAMUNGE_C_END

#endif
