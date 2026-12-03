/** @file netpbm.h
 *  @brief Binary Netpbm files: P6 (RGB), P5 (grayscale) and P4 (bitmap), 8-bit only.
 *
 *  Paths are NUL-terminated. Read images are library-allocated buffers (row-major, top row
 *  first; RGB for P6, Grayscale for P5 and P4) released with datamunge_free(). Header tokens
 *  are separated by whitespace and '#' comments; one byte follows the last header token.
 *
 *  C++: datamunge/image/netpbm.hpp (read_ppm, write_ppm, read_pgm, write_pgm, read_pbm,
 *  write_pbm) wraps this API.
 */
#ifndef DATAMUNGE_IMAGE_NETPBM_H
#define DATAMUNGE_IMAGE_NETPBM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/image/color.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Reads a P6 file as RGB (3 * width * height bytes).
 *  @return DATAMUNGE_OK; DATAMUNGE_RUNTIME_ERROR ("netpbm: cannot open '<path>' for reading",
 *          "netpbm: unexpected end of file while reading header", "netpbm: expected magic
 *          number 'P6', got '<token>'", "netpbm: expected an integer in the header, got
 *          '<token>'", "netpbm: width and height must be positive", "read_ppm: only 8-bit
 *          (maxval <= 255) files are supported", "read_ppm: truncated pixel data in '<path>'");
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_image_read_ppm(const char* path, uint8_t** data, int* width, int* height);

/** @brief Reads a P5 file as Grayscale (width * height bytes).
 *  @return As datamunge_image_read_ppm() with 'P5' and "read_pgm: ..." messages. */
DATAMUNGE_C_API datamunge_status datamunge_image_read_pgm(const char* path, uint8_t** data, int* width, int* height);

/** @brief Reads a P4 bitmap as Grayscale (set bits 0, clear bits 255; width * height bytes).
 *  @return As datamunge_image_read_ppm() with 'P4' and "read_pbm: truncated pixel data in
 *          '<path>'" (no maxval). */
DATAMUNGE_C_API datamunge_status datamunge_image_read_pbm(const char* path, uint8_t** data, int* width, int* height);

/** @brief Writes @p img as P6 ("P6\n<w> <h>\n255\n" then RGB bytes), converting to RGB first.
 *  @return DATAMUNGE_OK; DATAMUNGE_RUNTIME_ERROR ("netpbm: cannot open '<path>' for writing",
 *          "write_ppm: I/O error while writing '<path>'"); DATAMUNGE_NO_MEMORY; or a get_pixel
 *          error. Errors that only surface when the file is closed are not reported. */
DATAMUNGE_C_API datamunge_status datamunge_image_write_ppm(datamunge_image_ImageRef img, const char* path);

/** @brief Writes @p img as P5, converting to Grayscale first.
 *  @return As datamunge_image_write_ppm() with "write_pgm: ..." messages. */
DATAMUNGE_C_API datamunge_status datamunge_image_write_pgm(datamunge_image_ImageRef img, const char* path);

/** @brief Writes @p img as P4: luma strictly below @p threshold becomes a set (black) bit.
 *  @return As datamunge_image_write_ppm() with "write_pbm: ..." messages. */
DATAMUNGE_C_API datamunge_status datamunge_image_write_pbm(datamunge_image_ImageRef img, const char* path,
                                                           uint8_t threshold);

DATAMUNGE_C_END

#endif /* DATAMUNGE_IMAGE_NETPBM_H */
