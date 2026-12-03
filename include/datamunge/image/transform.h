/** @file transform.h
 *  @brief Geometric transforms of 8-bit images stored as (data, width, height, mode) buffers:
 *         nearest/bilinear resize, crop, flips, quarter turns and arbitrary bilinear rotation.
 *
 *  Destination buffers are caller-allocated (the *_size functions give rotated geometry).
 *  Pixels are read and written with image.h get/set_pixel (an unknown mode fails with
 *  DATAMUNGE_LOGIC_ERROR). C++: datamunge/image/transform.hpp (resize, crop, rotate, ...) wraps
 *  this API inline.
 */
#ifndef DATAMUNGE_IMAGE_TRANSFORM_H
#define DATAMUNGE_IMAGE_TRANSFORM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/image/color.h>
#include <datamunge/image/image.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Resampling filter of datamunge_image_resize() (C++ ResampleFilter, same values). */
typedef enum datamunge_image_ResampleFilter {
  DATAMUNGE_IMAGE_RESAMPLE_NEAREST  = 0, /**< Nearest source pixel centre. */
  DATAMUNGE_IMAGE_RESAMPLE_BILINEAR = 1  /**< Bilinear interpolation of the four neighbours. */
} datamunge_image_ResampleFilter;

/** @brief lround(a + t (b - a)) clamped to [0, 255]. */
DATAMUNGE_C_API uint8_t datamunge_image_detail_lerp_byte(uint8_t a, uint8_t b, double t);

/** @brief Bilinear sample of @p src at continuous pixel coordinates (x, y), edge-clamped.
 *  @return DATAMUNGE_OK or a get_pixel error. */
DATAMUNGE_C_API datamunge_status datamunge_image_detail_bilinear_sample(datamunge_image_ImageRef src, double x,
                                                                        double y, datamunge_image_Pixel* out);

/** @brief Resamples @p src to new_width x new_height into @p dst (same mode).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("resize: new dimensions must be positive",
 *          "resize: source image must be non-empty"). */
DATAMUNGE_C_API datamunge_status datamunge_image_resize(datamunge_image_ImageRef src, int new_width, int new_height,
                                                        datamunge_image_ResampleFilter filter, uint8_t* dst);

/** @brief Validates a crop rectangle of @p src.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("crop: width and height must be positive") or
 *          DATAMUNGE_OUT_OF_RANGE ("crop: rectangle extends outside the source image"). */
DATAMUNGE_C_API datamunge_status datamunge_image_crop_check(datamunge_image_ImageRef src, int x, int y, int width,
                                                            int height);

/** @brief Copies the width x height rectangle at (x, y) of @p src into @p dst.
 *  @return DATAMUNGE_OK or the crop_check() errors. */
DATAMUNGE_C_API datamunge_status datamunge_image_crop(datamunge_image_ImageRef src, int x, int y, int width, int height,
                                                      uint8_t* dst);

/** @brief Mirrors @p src left to right into @p dst. */
DATAMUNGE_C_API datamunge_status datamunge_image_flip_horizontal(datamunge_image_ImageRef src, uint8_t* dst);

/** @brief Mirrors @p src top to bottom into @p dst. */
DATAMUNGE_C_API datamunge_status datamunge_image_flip_vertical(datamunge_image_ImageRef src, uint8_t* dst);

/** @brief Geometry of a quarter-turn rotation by @p degrees (swapped for 90 and 270).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("rotate90: degrees must be a multiple of 90"). */
DATAMUNGE_C_API datamunge_status datamunge_image_rotate90_size(int width, int height, int degrees, int* out_width,
                                                               int* out_height);

/** @brief Counter-clockwise quarter-turn rotation of @p src by @p degrees into @p dst.
 *  @return DATAMUNGE_OK or the rotate90_size() error. */
DATAMUNGE_C_API datamunge_status datamunge_image_rotate90(datamunge_image_ImageRef src, int degrees, uint8_t* dst);

/** @brief Bounding-box geometry of rotating a width x height image by @p degrees (at least 1 x 1).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("rotate: source image must be non-empty"). */
DATAMUNGE_C_API datamunge_status datamunge_image_rotate_size(int width, int height, double degrees, int* out_width,
                                                             int* out_height);

/** @brief Rotates @p src by @p degrees about its centre with bilinear sampling into @p dst
 *         (rotate_size() geometry), filled with @p fill_color where no source pixel maps.
 *  @return DATAMUNGE_OK, the rotate_size() error or a pixel error. */
DATAMUNGE_C_API datamunge_status datamunge_image_rotate(datamunge_image_ImageRef src, double degrees,
                                                        datamunge_image_Pixel fill_color, uint8_t* dst);

DATAMUNGE_C_END

#endif /* DATAMUNGE_IMAGE_TRANSFORM_H */
