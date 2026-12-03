/** @file gaussian_double.h
 *  @brief Double-precision helpers for computer-vision kernels: luma extraction without uint8
 *         storage and a separable clamp-to-edge Gaussian blur of a double buffer.
 *
 *  Callers (structure-tensor smoothing, difference-of-Gaussian scale spaces, optical flow) need
 *  intermediate values outside [0, 255] or negative, which image buffers cannot hold.
 *
 *  C++: datamunge/cv/detail/gaussian_double.hpp (to_double_luma, smooth_doubles) wraps this API.
 *
 *  Reference: Gonzalez and Woods (2018), Digital Image Processing, 4th ed., Section 3.5.
 */
#ifndef DATAMUNGE_CV_DETAIL_GAUSSIAN_DOUBLE_H
#define DATAMUNGE_CV_DETAIL_GAUSSIAN_DOUBLE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Grey luma (datamunge_image_rgb_to_gray() of each expanded pixel) as doubles, row-major.
 *  @param data Image bytes.  @param width Columns.  @param height Rows.
 *  @param mode A datamunge_image_ImageMode value.
 *  @param out Receives width * height values.
 *  @return DATAMUNGE_OK or a datamunge_image_get_pixel() error. */
DATAMUNGE_C_API datamunge_status datamunge_cv_to_double_luma(const uint8_t* data, int width, int height, int mode,
                                                            double* out);

/** @brief Separable Gaussian blur with clamp-to-edge borders.
 *
 *  The radius is max(1, ceil(3 sigma)), with any value not representable as int (NaN, huge)
 *  giving radius 1; the normalised kernel holds exp(-i^2 / (2 sigma^2)) for |i| <= radius.
 *  Rows are filtered first, then columns. Entries of @p out past width * height are zero.
 *  @param data @p size row-major values.  @param size Buffer length (at least width * height
 *         when both are positive).
 *  @param width Columns.  @param height Rows.  @param sigma Standard deviation in pixels.
 *  @param out Receives @p size values (must not alias @p data).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("smooth_doubles: buffer smaller than
 *          width * height"); DATAMUNGE_LENGTH_ERROR ("smooth_doubles: kernel too large");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_cv_smooth_doubles(const double* data, size_t size, int width, int height,
                                                            double sigma, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CV_DETAIL_GAUSSIAN_DOUBLE_H */
