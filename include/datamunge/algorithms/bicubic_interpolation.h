/** @file bicubic_interpolation.h
 *  @brief Keys cubic-convolution kernel, bicubic interpolation on a regular grid and whole-grid
 *         resampling (nearest, bilinear, bicubic).
 *
 *  Grids are row-major by x: z[i * ny + j] is the sample at (xs[i], ys[j]); spacing is taken
 *  from the first two lines of each axis.
 *
 *  C++: datamunge/algorithms/bicubic_interpolation.hpp wraps this API (cubic_convolution_kernel,
 *  bicubic_interpolate, resample_grid, detail::bicubic_kernel, detail::bicubic_clamp).
 *
 *  Reference: R. Keys (1981), Cubic convolution interpolation for digital image processing,
 *  IEEE Trans. ASSP 29(6), 1153-1160.
 */
#ifndef DATAMUNGE_ALGORITHMS_BICUBIC_INTERPOLATION_H
#define DATAMUNGE_ALGORITHMS_BICUBIC_INTERPOLATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <math.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Resampling rule (values match C++ GridInterpolation). */
typedef enum datamunge_algorithms_GridInterpolation {
  DATAMUNGE_ALGORITHMS_GRID_NEAREST = 0,  /**< Nearest node. */
  DATAMUNGE_ALGORITHMS_GRID_BILINEAR = 1, /**< Bilinear blend of 2x2 nodes. */
  DATAMUNGE_ALGORITHMS_GRID_BICUBIC = 2   /**< Cubic convolution over 4x4 nodes. */
} datamunge_algorithms_GridInterpolation;

/** @brief Keys kernel with a = -1/2 (inline for hot loops).
 *  @param t Offset.  @return w(t). */
static inline double datamunge_algorithms_bicubic_kernel(double t) {
  const double a = -0.5;
  t = fabs(t);
  if (t <= 1.0) return ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0;
  if (t < 2.0) return (((t - 5.0) * t + 8.0) * t - 4.0) * a;
  return 0.0;
}

/** @brief Clamps a grid index into [0, n - 1].
 *  @param i Index.  @param n Axis length (>= 1).  @return The clamped index. */
static inline size_t datamunge_algorithms_bicubic_clamp(long i, size_t n) {
  if (i < 0) return 0;
  if (i >= (long)n) return n - 1;
  return (size_t)i;
}

/** @brief Keys kernel w_a(t).
 *  @param t Offset.  @param a Free parameter (C++ default -0.5).  @return w_a(t). */
DATAMUNGE_C_API double datamunge_algorithms_cubic_convolution_kernel(double t, double a);

/** @brief Bicubic interpolation at (x, y) with edge clamping.
 *  @param xs X lines.  @param nx Their number.  @param ys Y lines.  @param ny Their number.
 *  @param z Samples.  @param nz Their number (at least nx * ny).
 *  @param x Query x.  @param y Query y.  @param a Kernel parameter.  @param out Receives the value.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an axis with fewer than 2 lines or too few samples. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bicubic_interpolate(const double* xs, size_t nx,
                                                                          const double* ys, size_t ny,
                                                                          const double* z, size_t nz, double x,
                                                                          double y, double a, double* out);

/** @brief Evaluates the grid at every (new_xs[i], new_ys[j]).
 *  @param xs X lines.  @param nx Their number.  @param ys Y lines.  @param ny Their number.
 *  @param z Samples.  @param nz Their number (nx * ny).
 *  @param new_xs Target x.  @param new_nx Their number.  @param new_ys Target y.  @param new_ny Their number.
 *  @param method Rule.  @param a Kernel parameter for bicubic.
 *  @param out Receives new_nx * new_ny values, row-major by x (caller buffer).
 *  @param out_size Receives the number written (fewer only for a method outside the enum).
 *  @return DATAMUNGE_INVALID_ARGUMENT; statuses of datamunge_algorithms_bilinear_interpolate(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_resample_grid(
    const double* xs, size_t nx, const double* ys, size_t ny, const double* z, size_t nz, const double* new_xs,
    size_t new_nx, const double* new_ys, size_t new_ny, datamunge_algorithms_GridInterpolation method, double a,
    double* out, size_t* out_size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BICUBIC_INTERPOLATION_H */
