/** @file gradient.h
 *  @brief Sobel image gradients on a plain row-major grey-level grid.
 *
 *  C++: datamunge/cv/gradient.hpp wraps this API (datamunge::cv::sobel_gradient).
 */
#ifndef DATAMUNGE_CV_GRADIENT_H
#define DATAMUNGE_CV_GRADIENT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Sobel derivatives of a grey-level grid, divided by 8 so a unit ramp gives slope 1.
 *
 *  Borders are handled by clamping (replicating the edge pixels).
 *  @param gray Row-major intensities, @p size values.
 *  @param size Number of values, must equal width * height.
 *  @param width Columns (at least 1).  @param height Rows (at least 1).
 *  @param gx Receives @p size horizontal derivatives (caller buffer; positive when intensity
 *         rises to the right).
 *  @param gy Receives @p size vertical derivatives (caller buffer; positive downwards).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("sobel_gradient: gray must hold
 *          width*height values"). */
DATAMUNGE_C_API datamunge_status datamunge_cv_sobel_gradient(const double* gray, size_t size, int width, int height,
                                                             double* gx, double* gy);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CV_GRADIENT_H */
