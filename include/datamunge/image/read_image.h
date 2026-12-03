/** @file read_image.h
 *  @brief Reads an image file of any supported format, chosen by its leading bytes.
 *
 *  C++: datamunge/image/read_image.hpp (read_image) wraps this API.
 */
#ifndef DATAMUNGE_IMAGE_READ_IMAGE_H
#define DATAMUNGE_IMAGE_READ_IMAGE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/image/image.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Reads the image at @p path, dispatching on its first 8 bytes rather than its
 *         extension: PNG (datamunge_image_read_png), JPEG (datamunge_image_decode_jpeg with
 *         default options: Grayscale or RGB), BMP (datamunge_image_read_bmp), and binary
 *         Netpbm P6/P5/P4 (datamunge_image_read_ppm/_pgm/_pbm).
 *  @param path NUL-terminated file path.
 *  @param data Receives width * height * mode bytes (datamunge_alloc(); release with datamunge_free()).
 *  @param width Receives the width.  @param height Receives the height.
 *  @param mode Receives the datamunge_image_ImageMode.
 *  @return DATAMUNGE_OK; DATAMUNGE_RUNTIME_ERROR ("read_image: cannot open <path>",
 *          "read_image: unrecognised image format in <path>"); otherwise the status of the
 *          format reader (for JPEG, DATAMUNGE_IO_ERROR with errno set when the file cannot be
 *          read, as datamunge_image_jpeg_read_file reports it). */
DATAMUNGE_C_API datamunge_status datamunge_image_read_image(const char* path, uint8_t** data, int* width, int* height,
                                                            int* mode);

DATAMUNGE_C_END

#endif /* DATAMUNGE_IMAGE_READ_IMAGE_H */
