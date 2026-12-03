/** @file color.h
 *  @brief Colour-space conversions (BT.601 luma, HSV) and channel-layout conversions of 8-bit
 *         images stored as (data, width, height, mode) buffers (see image.h).
 *
 *  C++: datamunge/image/color.hpp (rgb_to_gray, to_grayscale, split_channels, ...) wraps this
 *  API inline.
 */
#ifndef DATAMUNGE_IMAGE_COLOR_H
#define DATAMUNGE_IMAGE_COLOR_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/image/image.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief A colour in HSV space: h in [0, 360), s and v in [0, 1] (C++ HSV). */
typedef struct datamunge_image_HSV {
  double h; /**< Hue in degrees. */
  double s; /**< Saturation. */
  double v; /**< Value. */
} datamunge_image_HSV;

/** @brief A read-only image: bytes plus geometry and a datamunge_image_ImageMode value. */
typedef struct datamunge_image_ImageRef {
  const uint8_t* data;   /**< width * height * mode bytes. */
  int            width;  /**< Columns. */
  int            height; /**< Rows. */
  int            mode;   /**< A datamunge_image_ImageMode value. */
} datamunge_image_ImageRef;

/** @brief BT.601 luma lround(0.299 r + 0.587 g + 0.114 b) clamped to [0, 255]. */
DATAMUNGE_C_API uint8_t datamunge_image_rgb_to_gray(uint8_t r, uint8_t g, uint8_t b);

/** @brief RGB to HSV (hue in [0, 360)). */
DATAMUNGE_C_API datamunge_image_HSV datamunge_image_rgb_to_hsv(uint8_t r, uint8_t g, uint8_t b);

/** @brief HSV to an opaque RGB pixel (channels rounded and clamped to [0, 255]). */
DATAMUNGE_C_API datamunge_image_Pixel datamunge_image_hsv_to_rgb(datamunge_image_HSV hsv);

/** @brief Converts @p src to Grayscale into @p dst (width * height bytes); alpha is dropped.
 *  @return DATAMUNGE_OK or the get_pixel error of an unknown mode. */
DATAMUNGE_C_API datamunge_status datamunge_image_to_grayscale(datamunge_image_ImageRef src, uint8_t* dst);

/** @brief Converts @p src to RGB into @p dst (3 * width * height bytes); grey expands to r = g = b.
 *  @return DATAMUNGE_OK or the get_pixel error of an unknown mode. */
DATAMUNGE_C_API datamunge_status datamunge_image_to_rgb(datamunge_image_ImageRef src, uint8_t* dst);

/** @brief Converts @p src to RGBA into @p dst (4 * width * height bytes), keeping its alpha.
 *  @return DATAMUNGE_OK or the get_pixel error of an unknown mode. */
DATAMUNGE_C_API datamunge_status datamunge_image_to_rgba(datamunge_image_ImageRef src, uint8_t* dst);

/** @brief Splits @p src into one Grayscale plane per stored channel, in channel order.
 *  @param dst Receives mode planes of width * height bytes each, one after the other. */
DATAMUNGE_C_API void datamunge_image_split_channels(datamunge_image_ImageRef src, uint8_t* dst);

/** @brief Checks @p count planes for merge_channels() and returns their common size.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("merge_channels: expected 1 to 4 planes",
 *          "merge_channels: all planes must share the same dimensions"). */
DATAMUNGE_C_API datamunge_status datamunge_image_merge_channels_check(const datamunge_image_ImageRef* planes,
                                                                      size_t count, int* width, int* height);

/** @brief Combines @p count planes (each read through get_pixel().r) into an image of mode
 *         @p count, alpha 255 unless a fourth plane is given.
 *  @param dst Receives count * width * height bytes.
 *  @return DATAMUNGE_OK, the merge_channels_check() errors or a get_pixel error. */
DATAMUNGE_C_API datamunge_status datamunge_image_merge_channels(const datamunge_image_ImageRef* planes, size_t count,
                                                                uint8_t* dst);

DATAMUNGE_C_END

#endif /* DATAMUNGE_IMAGE_COLOR_H */
