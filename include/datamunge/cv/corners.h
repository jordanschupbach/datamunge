/** @file corners.h
 *  @brief Corner detectors over 8-bit images: the Gaussian-smoothed structure tensor, Harris
 *         and Shi-Tomasi responses with non-maximum suppression, and the FAST circle test.
 *
 *  Detected corners are returned sorted by descending response with a stable merge sort (equal
 *  responses keep row-major scan order).
 *
 *  C++: datamunge/cv/corners.hpp (Corner, detail::structure_tensor,
 *  detail::extract_local_maxima, harris_corners, shi_tomasi_corners, fast_corners) wraps this
 *  API inline.
 *
 *  References: C. Harris and M. Stephens (1988), A combined corner and edge detector, Alvey
 *  Vision Conference; J. Shi and C. Tomasi (1994), Good features to track, CVPR; E. Rosten and
 *  T. Drummond (2006), Machine learning for high-speed corner detection, ECCV.
 */
#ifndef DATAMUNGE_CV_CORNERS_H
#define DATAMUNGE_CV_CORNERS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/image/color.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A detected corner (C++ Corner, same layout). */
typedef struct datamunge_cv_Corner {
  int x;           /**< Column. */
  int y;           /**< Row. */
  double response; /**< Detector-specific score (higher is stronger). */
} datamunge_cv_Corner;

/** @brief Gaussian-smoothed structure tensor: clamp-to-edge Sobel gradients of the luma, their
 *         products, each smoothed with datamunge_cv_smooth_doubles().
 *  @param img Source image.  @param sigma Window sigma.
 *  @param sxx Receives width * height smoothed Ix^2.  @param syy Receives smoothed Iy^2.
 *  @param sxy Receives smoothed Ix*Iy.
 *  @return DATAMUNGE_OK, a luma / smoothing error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_cv_structure_tensor(datamunge_image_ImageRef img, double sigma, double* sxx,
                                                               double* syy, double* sxy);

/** @brief Strict local maxima above @p threshold (no neighbour in the (2 nms_radius + 1)^2 window
 *         is greater), sorted by descending response.
 *  @param response width * height row-major values.  @param width Columns.  @param height Rows.
 *  @param threshold Values <= threshold are skipped.  @param nms_radius Window radius.
 *  @param out Receives the corners (datamunge_free).  @param count Receives their number.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_cv_extract_local_maxima(const double* response, int width, int height,
                                                                   double threshold, int nms_radius,
                                                                   datamunge_cv_Corner** out, size_t* count);

/** @brief Harris corners: det(M) - k trace(M)^2, thresholded at threshold_ratio times the first
 *         maximum response, then extract_local_maxima(). An empty image gives no corners.
 *  @return DATAMUNGE_OK, a structure_tensor() error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_cv_harris_corners(datamunge_image_ImageRef img, double k, double sigma,
                                                             double threshold_ratio, int nms_radius,
                                                             datamunge_cv_Corner** out, size_t* count);

/** @brief Shi-Tomasi corners: the smaller structure-tensor eigenvalue, then the Harris pipeline.
 *  @return DATAMUNGE_OK, a structure_tensor() error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_cv_shi_tomasi_corners(datamunge_image_ImageRef img, double sigma,
                                                                 double threshold_ratio, int nms_radius,
                                                                 datamunge_cv_Corner** out, size_t* count);

/** @brief FAST corners: the longest contiguous arc of the radius-3 Bresenham circle that is all
 *         brighter than center + threshold or all darker than center - threshold must have at
 *         least @p min_contiguous pixels; the response is the arc's mean absolute deviation.
 *  @return DATAMUNGE_OK, a luma error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_cv_fast_corners(datamunge_image_ImageRef img, int threshold,
                                                           int min_contiguous, datamunge_cv_Corner** out,
                                                           size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CV_CORNERS_H */
