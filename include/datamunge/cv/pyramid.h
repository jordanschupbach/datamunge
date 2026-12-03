/** @file pyramid.h
 *  @brief Gaussian and Laplacian image pyramids over 8-bit images.
 *
 *  Each level is Gaussian-blurred (datamunge_image_gaussian_blur()) then halved with bilinear
 *  datamunge_image_resize(); Laplacian levels store the signed difference re-centred at 128.
 *
 *  C++: datamunge/cv/pyramid.hpp (gaussian_pyramid, detail::signed_difference_image,
 *  laplacian_pyramid) wraps this API inline.
 *
 *  Reference: P. J. Burt and E. H. Adelson (1983), The Laplacian pyramid as a compact image
 *  code, IEEE Transactions on Communications 31(4), 532-540.
 */
#ifndef DATAMUNGE_CV_PYRAMID_H
#define DATAMUNGE_CV_PYRAMID_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/image/color.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One library-allocated pyramid level in the source image's mode. */
typedef struct datamunge_cv_PyramidLevel {
  uint8_t* data; /**< width * height * mode bytes (datamunge_free; NULL when empty). */
  int width;     /**< Columns. */
  int height;    /**< Rows. */
} datamunge_cv_PyramidLevel;

/** @brief Frees every level's data and the array (NULL is ignored).
 *  @param levels The levels.  @param count Their number. */
DATAMUNGE_C_API void datamunge_cv_pyramid_free(datamunge_cv_PyramidLevel* levels, size_t count);

/** @brief Per-channel (cur - upsampled + 128) clamped to [0, 255], alpha 255 for channels not
 *         written (the first channel_count(mode) of r, g, b, a are computed).
 *  @param cur Current level.  @param upsampled Image read at the same coordinates.
 *  @param dst Receives cur.width * cur.height * cur.mode bytes in cur's mode.
 *  @return DATAMUNGE_OK or a datamunge_image_get_pixel() / set_pixel() error. */
DATAMUNGE_C_API datamunge_status datamunge_cv_signed_difference_image(datamunge_image_ImageRef cur,
                                                                      datamunge_image_ImageRef upsampled,
                                                                      uint8_t* dst);

/** @brief Gaussian pyramid: level 0 is a copy of @p img; stops early once a level is at most
 *         1 pixel wide or tall.
 *  @param img Source.  @param levels Maximum level count (at least 1).  @param sigma Blur sigma.
 *  @param out Receives the levels (datamunge_cv_pyramid_free).  @param count Receives their number.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("gaussian_pyramid: levels must be at least
 *          1"); a gaussian_blur / resize error; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_cv_gaussian_pyramid(datamunge_image_ImageRef img, int levels, double sigma,
                                                               datamunge_cv_PyramidLevel** out, size_t* count);

/** @brief Laplacian pyramid: signed differences of consecutive Gaussian levels (the coarser one
 *         resized back up bilinearly), then the last Gaussian level as is.
 *  @return As datamunge_cv_gaussian_pyramid(), plus signed_difference_image() errors. */
DATAMUNGE_C_API datamunge_status datamunge_cv_laplacian_pyramid(datamunge_image_ImageRef img, int levels,
                                                                double sigma, datamunge_cv_PyramidLevel** out,
                                                                size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CV_PYRAMID_H */
