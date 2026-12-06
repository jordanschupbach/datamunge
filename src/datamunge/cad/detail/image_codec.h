/** @file image_codec.h
 *  @brief Private CAD image format dispatch and header dimensions.
 */
#ifndef DATAMUNGE_CAD_DETAIL_IMAGE_CODEC_H
#define DATAMUNGE_CAD_DETAIL_IMAGE_CODEC_H

#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Detects PNG, JPEG, BMP or GIF and decodes pixels to row-major RGBA8.
 *  @param data Borrowed image bytes.
 *  @param size Number of readable bytes.
 *  @param width Receives the decoded width on success.
 *  @param height Receives the decoded height on success.
 *  @param pixels Receives the decoded pixels on success. Release with datamunge_free()
 *                or the supplied allocator's matching free function.
 *  @param allocate Optional allocator, or NULL to use datamunge_alloc().
 *  @return DATAMUNGE_OK, DATAMUNGE_RUNTIME_ERROR for unrecognized or malformed data,
 *          or an allocation, size, or argument status from the decoder.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_image_decode(const unsigned char* data, size_t size,
    int* width, int* height, unsigned char** pixels, void* (*allocate)(size_t));

/** @brief Reads and decodes an image file to RGBA8.
 *  @param path Native narrow file path, terminated by a NUL.
 *  @param width Receives the decoded width on success.
 *  @param height Receives the decoded height on success.
 *  @param pixels Receives the decoded pixels. Ownership follows datamunge_cad_image_decode().
 *  @param allocate Optional pixel allocator, or NULL to use datamunge_alloc().
 *  @return The decode status, DATAMUNGE_IO_ERROR if the file cannot be read,
 *          or an allocation, size or argument status.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_image_decode_file(const char* path,
    int* width, int* height, unsigned char** pixels, void* (*allocate)(size_t));

/** @brief Reads PNG, JPEG, BMP or GIF dimensions without decoding the pixels.
 *
 *  A successful header read does not imply that the entire image is decodable.
 *  @param data Borrowed image bytes.
 *  @param size Number of readable bytes.
 *  @param width Receives width on success if non-NULL.
 *  @param height Receives height on success if non-NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_RUNTIME_ERROR.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_image_dimensions(const unsigned char* data,
    size_t size, int* width, int* height);

/** @brief Reads a file and inspects its image dimensions.
 *  @param path Native narrow file path, terminated by a NUL.
 *  @param width Receives width on success if non-NULL.
 *  @param height Receives height on success if non-NULL.
 *  @return The dimension status, DATAMUNGE_IO_ERROR if the file cannot be read,
 *          or an allocation, size or argument status.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_image_dimensions_file(const char* path,
    int* width, int* height);

DATAMUNGE_C_END

#endif
