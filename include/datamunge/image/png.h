/** @file png.h
 *  @brief 8-bit, non-interlaced, non-palette PNG files (color types 0/2/4/6) on the library's
 *         own zlib codec (zlib_codec.h) and CRC-32 (detail/crc32.h).
 *
 *  Paths are NUL-terminated. Read images are library-allocated buffers (row-major, top row
 *  first, the mode's channel count per pixel) released with datamunge_free(). Messages are
 *  limited to the error buffer (4095 bytes), so a very long path is cut short in them.
 *
 *  C++: datamunge/image/png.hpp (read_png, write_png) wraps this API.
 */
#ifndef DATAMUNGE_IMAGE_PNG_H
#define DATAMUNGE_IMAGE_PNG_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/image/color.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Reads the PNG file at @p path.
 *
 *  Chunks are read up to IEND with their CRCs checked; IDAT data is concatenated and
 *  inflated to exactly (width * channels + 1) * height bytes, then the scanline filters
 *  (None, Sub, Up, Average, Paeth) are undone. Ancillary chunks are ignored.
 *  @param path File path.
 *  @param data Receives width * height * channels bytes.
 *  @param width Receives the width.  @param height Receives the height.
 *  @param mode Receives the datamunge_image_ImageMode (GRAYSCALE for color type 0, RGB for 2,
 *              GRAYSCALE_ALPHA for 4, RGBA for 6).
 *  @return DATAMUNGE_OK; DATAMUNGE_RUNTIME_ERROR ("read_png: cannot open '<path>' for reading",
 *          "read_png: not a PNG file (bad signature) in '<path>'", "read_png: unexpected end of
 *          file", "read_png: truncated chunk header", "read_png: truncated chunk data",
 *          "read_png: chunk CRC mismatch (corrupt file)", "read_png: missing or malformed IHDR
 *          chunk in '<path>'", "read_png: invalid dimensions in '<path>'", "read_png: only
 *          8-bit depth PNGs are supported (got bit depth <n>)", "read_png: unsupported PNG
 *          compression/filter method", "read_png: Adam7-interlaced PNGs are not supported",
 *          "read_png: unsupported PNG color type (<n>); only grayscale/RGB/RGBA/grayscale+alpha
 *          (color types 0/2/4/6) are supported, not indexed-color", "read_png: no IDAT data in
 *          '<path>'", "read_png: failed to decompress IDAT stream in '<path>' (<zlib error>)",
 *          "read_png: invalid scanline filter type (<n>)"); DATAMUNGE_LENGTH_ERROR
 *          ("vector::reserve", a decompressed size past PTRDIFF_MAX); a
 *          datamunge_image_buffer_size() error (a width or height past INT_MAX); or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_image_read_png(const char* path, uint8_t** data, int* width, int* height,
                                                          int* mode);

/** @brief Writes @p img as an 8-bit, non-interlaced PNG whose color type is the image mode
 *         (no conversion): IHDR, one IDAT of the zlib-compressed (level 6) scanlines, each
 *         with filter type 0 (None), and IEND.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("write_png: image must be non-empty");
 *          DATAMUNGE_RUNTIME_ERROR ("write_png: cannot open '<path>' for writing", "write_png:
 *          I/O error while writing '<path>'"); DATAMUNGE_LOGIC_ERROR ("write_png: unreachable
 *          mode") for an unknown mode; or DATAMUNGE_NO_MEMORY. Errors that only surface when
 *          the file is closed are not reported (as in the C++ original). */
DATAMUNGE_C_API datamunge_status datamunge_image_write_png(datamunge_image_ImageRef img, const char* path);

DATAMUNGE_C_END

#endif /* DATAMUNGE_IMAGE_PNG_H */
