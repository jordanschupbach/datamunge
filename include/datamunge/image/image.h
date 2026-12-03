/** @file image.h
 *  @brief Interleaved 8-bit raster pixels: row-major, top-left origin, 1 to 4 channels.
 *
 *  An image is a caller-owned byte buffer of width * height * channels bytes plus its shape;
 *  these functions expand and truncate between the stored channels and RGBA pixels. The pixel
 *  accessors are static inline (hot paths).
 *
 *  C++: datamunge/image/image.hpp wraps this API (datamunge::image::Image).
 */
#ifndef DATAMUNGE_IMAGE_IMAGE_H
#define DATAMUNGE_IMAGE_IMAGE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Pixel layout; the value is the number of stored bytes per pixel. */
typedef enum datamunge_image_ImageMode {
  DATAMUNGE_IMAGE_GRAYSCALE = 1,       /**< One grey byte. */
  DATAMUNGE_IMAGE_GRAYSCALE_ALPHA = 2, /**< Grey and alpha. */
  DATAMUNGE_IMAGE_RGB = 3,             /**< Red, green, blue. */
  DATAMUNGE_IMAGE_RGBA = 4             /**< Red, green, blue, alpha. */
} datamunge_image_ImageMode;

/** @brief A pixel in expanded RGBA form. */
typedef struct datamunge_image_Pixel {
  uint8_t r; /**< Red (grey for grey modes). */
  uint8_t g; /**< Green. */
  uint8_t b; /**< Blue. */
  uint8_t a; /**< Alpha (255 = opaque). */
} datamunge_image_Pixel;

/** @brief Stored bytes per pixel of @p mode (the mode's value). */
DATAMUNGE_C_INLINE int datamunge_image_channel_count(int mode) { return mode; }

/** @brief Buffer size width * height * channels for a new image (the channel count converted to
 *         size_t as is).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("Image: width and height must be
 *          non-negative"). */
DATAMUNGE_C_API datamunge_status datamunge_image_buffer_size(int width, int height, int mode, size_t* out);

/** @brief Byte offset of pixel (x, y).
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE ("Image: pixel coordinates out of range"). */
DATAMUNGE_C_INLINE datamunge_status datamunge_image_pixel_offset(int width, int height, int mode, int x, int y,
                                                                size_t* out) {
  if (x < 0 || x >= width || y < 0 || y >= height)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Image: pixel coordinates out of range");
  *out = ((size_t)y * (size_t)width + (size_t)x) * (size_t)datamunge_image_channel_count(mode);
  return DATAMUNGE_OK;
}

/** @brief Reads pixel (x, y), expanding grey to r = g = b and a missing alpha to 255.
 *  @param data The image bytes.  @param width Columns.  @param height Rows.
 *  @param mode A datamunge_image_ImageMode value.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE ("Image: pixel coordinates out of range") or
 *          DATAMUNGE_LOGIC_ERROR ("Image::get_pixel: unreachable mode"). */
DATAMUNGE_C_INLINE datamunge_status datamunge_image_get_pixel(const uint8_t* data, int width, int height, int mode,
                                                             int x, int y, datamunge_image_Pixel* out) {
  size_t base = 0;
  DATAMUNGE_TRY(datamunge_image_pixel_offset(width, height, mode, x, y, &base));
  switch (mode) {
    case DATAMUNGE_IMAGE_GRAYSCALE:
      out->r = out->g = out->b = data[base];
      out->a = 255;
      return DATAMUNGE_OK;
    case DATAMUNGE_IMAGE_GRAYSCALE_ALPHA:
      out->r = out->g = out->b = data[base];
      out->a = data[base + 1];
      return DATAMUNGE_OK;
    case DATAMUNGE_IMAGE_RGB:
      out->r = data[base];
      out->g = data[base + 1];
      out->b = data[base + 2];
      out->a = 255;
      return DATAMUNGE_OK;
    case DATAMUNGE_IMAGE_RGBA:
      out->r = data[base];
      out->g = data[base + 1];
      out->b = data[base + 2];
      out->a = data[base + 3];
      return DATAMUNGE_OK;
    default:
      return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Image::get_pixel: unreachable mode");
  }
}

/** @brief Writes pixel (x, y), keeping only the mode's channels (grey takes r).
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE ("Image: pixel coordinates out of range") or
 *          DATAMUNGE_LOGIC_ERROR ("Image::set_pixel: unreachable mode"). */
DATAMUNGE_C_INLINE datamunge_status datamunge_image_set_pixel(uint8_t* data, int width, int height, int mode, int x,
                                                             int y, datamunge_image_Pixel p) {
  size_t base = 0;
  DATAMUNGE_TRY(datamunge_image_pixel_offset(width, height, mode, x, y, &base));
  switch (mode) {
    case DATAMUNGE_IMAGE_GRAYSCALE:
      data[base] = p.r;
      return DATAMUNGE_OK;
    case DATAMUNGE_IMAGE_GRAYSCALE_ALPHA:
      data[base] = p.r;
      data[base + 1] = p.a;
      return DATAMUNGE_OK;
    case DATAMUNGE_IMAGE_RGB:
      data[base] = p.r;
      data[base + 1] = p.g;
      data[base + 2] = p.b;
      return DATAMUNGE_OK;
    case DATAMUNGE_IMAGE_RGBA:
      data[base] = p.r;
      data[base + 1] = p.g;
      data[base + 2] = p.b;
      data[base + 3] = p.a;
      return DATAMUNGE_OK;
    default:
      return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Image::set_pixel: unreachable mode");
  }
}

/** @brief Sets every pixel to @p p (row by row).
 *  @return DATAMUNGE_OK or DATAMUNGE_LOGIC_ERROR ("Image::set_pixel: unreachable mode") for an
 *          unknown mode of a nonempty image. */
DATAMUNGE_C_API datamunge_status datamunge_image_fill(uint8_t* data, int width, int height, int mode,
                                                      datamunge_image_Pixel p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_IMAGE_IMAGE_H */
