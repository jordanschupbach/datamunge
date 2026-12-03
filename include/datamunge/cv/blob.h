/** @file blob.h
 *  @brief Single-octave Difference-of-Gaussians blob detection over 8-bit images.
 *
 *  C++: datamunge/cv/blob.hpp (KeyPoint, dog_blobs) wraps this API inline.
 *
 *  Reference: D. G. Lowe (2004), Distinctive image features from scale-invariant keypoints,
 *  International Journal of Computer Vision 60(2), 91-110.
 */
#ifndef DATAMUNGE_CV_BLOB_H
#define DATAMUNGE_CV_BLOB_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/image/color.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A detected blob (C++ KeyPoint, same layout). */
typedef struct datamunge_cv_KeyPoint {
  int x;           /**< Column. */
  int y;           /**< Row. */
  double scale;    /**< Gaussian sigma of the DoG layer. */
  double response; /**< DoG response at that scale. */
} datamunge_cv_KeyPoint;

/** @brief Difference-of-Gaussians blob detection.
 *
 *  Builds num_scales + 1 blurs (datamunge_cv_smooth_doubles() of the luma) at
 *  sigma_i = sigma0 * 2^(i / num_scales), differences consecutive pairs and keeps every strict
 *  26-neighbour extremum of the inner layers with |response| >= threshold, scanning layer, row,
 *  column.
 *  @param img Source image.  @param num_scales DoG layers (at least 2).  @param sigma0 First sigma.
 *  @param threshold Minimum |response|.
 *  @param out Receives the keypoints (datamunge_free; may be NULL when @p count is 0).
 *  @param count Receives their number.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("dog_blobs: num_scales must be at least 2");
 *          the datamunge_cv_to_double_luma() / datamunge_cv_smooth_doubles() errors;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_cv_dog_blobs(datamunge_image_ImageRef img, int num_scales, double sigma0,
                                                        double threshold, datamunge_cv_KeyPoint** out, size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CV_BLOB_H */
