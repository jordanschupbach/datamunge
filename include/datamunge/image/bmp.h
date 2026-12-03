/** @file bmp.h
 *  @brief Uncompressed (BI_RGB) Windows BMP files: read 8-bit palette, 24-bit and 32-bit
 *         images as RGB; write 24-bit BGR.
 *
 *  Paths are NUL-terminated. Read images are library-allocated RGB buffers (3 bytes per
 *  pixel, row-major, top row first) released with datamunge_free().
 *
 *  C++: datamunge/image/bmp.hpp (read_bmp, write_bmp) wraps this API.
 */
#ifndef DATAMUNGE_IMAGE_BMP_H
#define DATAMUNGE_IMAGE_BMP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/image/color.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Reads the BMP file at @p path as an RGB image.
 *
 *  32-bit pixels are BGRx (the fourth byte is ignored). A bottom-up file (positive height) is
 *  flipped to top-row-first. An 8-bit palette index past the palette reads as black (the
 *  C++ original indexed out of bounds).
 *  @param path File path.  @param data Receives width * height * 3 bytes (NULL when empty).
 *  @param width Receives the width.  @param height Receives the height (may be 0).
 *  @return DATAMUNGE_OK; DATAMUNGE_RUNTIME_ERROR ("read_bmp: cannot open '<path>' for reading",
 *          "read_bmp: not a BMP file (bad magic) in '<path>'", "read_bmp: unsupported
 *          (pre-BITMAPINFOHEADER) DIB header in '<path>'", "read_bmp: only uncompressed (BI_RGB)
 *          BMP files are supported", "read_bmp: invalid width in '<path>'", "read_bmp:
 *          unsupported bit depth (<bpp>) in '<path>'", "read_bmp: truncated pixel data in
 *          '<path>'"); or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_image_read_bmp(const char* path, uint8_t** data, int* width, int* height);

/** @brief Writes @p img as a 24-bit bottom-up BGR BMP (BITMAPINFOHEADER, BI_RGB, 2835 pixels
 *         per metre), converting it to RGB first (alpha dropped).
 *  @return DATAMUNGE_OK; DATAMUNGE_RUNTIME_ERROR ("write_bmp: cannot open '<path>' for writing",
 *          "write_bmp: I/O error while writing '<path>'"); DATAMUNGE_NO_MEMORY; or a get_pixel
 *          error of an unknown mode. Errors that only surface when the file is closed are not
 *          reported (as in the C++ original). */
DATAMUNGE_C_API datamunge_status datamunge_image_write_bmp(datamunge_image_ImageRef img, const char* path);

DATAMUNGE_C_END

#endif /* DATAMUNGE_IMAGE_BMP_H */
