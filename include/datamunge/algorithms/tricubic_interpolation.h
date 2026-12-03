/** @file tricubic_interpolation.h
 *  @brief Separable tricubic (Keys a = -1/2) interpolation on uniform 3-D grids with the 64
 *         clamped sample indices and product weights, and the smooth-volume line experiment.
 *
 *  C++: datamunge/algorithms/tricubic_interpolation.hpp wraps this API (tricubic_work,
 *  tricubic_interpolate, tricubic_example).
 *
 *  Reference: R. G. Keys (1981), Cubic convolution interpolation for digital image processing,
 *  IEEE Transactions on Acoustics, Speech, and Signal Processing 29(6), 1153-1160.
 */
#ifndef DATAMUNGE_ALGORITHMS_TRICUBIC_INTERPOLATION_H
#define DATAMUNGE_ALGORITHMS_TRICUBIC_INTERPOLATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Number of samples in a tricubic neighbourhood. */
#define DATAMUNGE_ALGORITHMS_TRICUBIC_SAMPLES 64

/** @brief Tricubic value at (x, y, z) with its neighbourhood.
 *  @param xs X nodes (at least 2, finite, increasing, uniform to 1e-10 relative).  @param nx Their number.
 *  @param ys Y nodes.  @param ny Their number.  @param zs Z nodes.  @param nz Their number.
 *  @param v Row-major nx*ny*nz finite volume (at most 1000000 cells).  @param nv Its length.
 *  @param x Query x.  @param y Query y.  @param z Query z (finite, within the closed axes).
 *  @param indices Receives 64 clamped flat indices in l, m, n order (may be NULL).
 *  @param weights Receives the 64 product weights (may be NULL).
 *  @param value Receives the result.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("tricubic: nonfinite query", "tricubic: axis size",
 *          "tricubic: spacing", "tricubic: nonuniform axis", "tricubic: volume shape",
 *          "tricubic: nonfinite volume", "tricubic: query outside volume");
 *          DATAMUNGE_LENGTH_ERROR "tricubic: volume limit"; DATAMUNGE_OVERFLOW "tricubic: result overflow". */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tricubic_work(const double* xs, size_t nx, const double* ys,
                                                                    size_t ny, const double* zs, size_t nz,
                                                                    const double* v, size_t nv, double x, double y,
                                                                    double z, size_t* indices, double* weights,
                                                                    double* value);

/** @brief Number of points on the example line. */
#define DATAMUNGE_ALGORITHMS_TRICUBIC_EXAMPLE_POINTS 101

/** @brief Smooth-volume line experiment: a 9^3 sampling of exp(-0.08 r^2) cos(0.6x + 0.4y - 0.3z)
 *         on [-2.8, 2.8]^3, evaluated at x = -2.5..2.5 (step 0.05), y = 0.35, z = -0.5.
 *  @param x Receives the 101 abscissae.  @param truth Receives the analytic values.
 *  @param cubic Receives the tricubic values.  @param linear Receives the trilinear values.
 *  @return DATAMUNGE_OK (statuses of datamunge_algorithms_tricubic_work() otherwise). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tricubic_example(double* x, double* truth, double* cubic,
                                                                       double* linear);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TRICUBIC_INTERPOLATION_H */
