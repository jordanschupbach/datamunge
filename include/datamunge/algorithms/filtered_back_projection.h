/** @file filtered_back_projection.h
 *  @brief Unit-grid pixel splatting (Radon transform), finite Ram-Lak filtering and parallel-beam
 *         backprojection.
 *
 *  Images are N x N row-major. A sinogram has one row per view angle and one column per detector;
 *  outputs are row-major and library-allocated (release with datamunge_free()). Sinogram inputs
 *  are given as row pointers with per-row widths, so ragged input is reported, as in C++.
 *
 *  C++: datamunge/algorithms/filtered_back_projection.hpp wraps this API.
 *
 *  Reference: Kak and Slaney (1988), Principles of Computerized Tomographic Imaging, ch. 3.
 */
#ifndef DATAMUNGE_ALGORITHMS_FILTERED_BACK_PROJECTION_H
#define DATAMUNGE_ALGORITHMS_FILTERED_BACK_PROJECTION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Centered disk of @p radius and @p intensity on an N x N grid (N*N values in *out).
 *  @return DATAMUNGE_INVALID_ARGUMENT on N <= 0, bad radius or nonfinite intensity;
 *          DATAMUNGE_LENGTH_ERROR when N*N exceeds container limits; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_disk_phantom(int N, double radius, double intensity,
                                                                   double** out);

/** @brief @p count angles pi*i/count in [0, pi) (*out has count values).
 *  @return DATAMUNGE_INVALID_ARGUMENT if count == 0; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_parallel_projection_angles(size_t count, double** out);

/** @brief Splats @p image (N*N values) into an angle_count x detectors sinogram (*out, row-major).
 *  @return DATAMUNGE_INVALID_ARGUMENT on bad sizes or nonfinite input; DATAMUNGE_LENGTH_ERROR;
 *          DATAMUNGE_OVERFLOW on nonfinite accumulation; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_radon_transform(const double* image, size_t image_size, int N,
                                                                      const double* angles, size_t angle_count,
                                                                      int detectors, double** out);

/** @brief Ram-Lak filters each row (*out is row_count x *width row-major; NULL and 0 for no rows).
 *  @return DATAMUNGE_INVALID_ARGUMENT on zero-width or ragged rows or nonfinite samples;
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ram_lak_filter(const double* const* rows, const size_t* widths,
                                                                     size_t row_count, double** out, size_t* width);

/** @brief Backprojects the sinogram onto an N x N image (*out) with scale pi/angle_count.
 *  @return DATAMUNGE_INVALID_ARGUMENT on bad sizes or nonfinite input; DATAMUNGE_LENGTH_ERROR;
 *          DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_back_projection(const double* const* rows, const size_t* widths,
                                                                      size_t row_count, int N, const double* angles,
                                                                      size_t angle_count, int detectors, double** out);

/** @brief Ram-Lak filtering followed by backprojection (*out is N x N).
 *  @return As datamunge_algorithms_back_projection(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_filtered_back_projection(
    const double* const* rows, const size_t* widths, size_t row_count, int N, const double* angles,
    size_t angle_count, int detectors, double** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_FILTERED_BACK_PROJECTION_H */
