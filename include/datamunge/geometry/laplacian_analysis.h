/** @file laplacian_analysis.h
 *  @brief Seeded noisy pinned-curve fixture for Laplacian smoothing studies and a widened
 *         matched-point mean squared error.
 *
 *  C++: datamunge/geometry/laplacian_analysis.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_LAPLACIAN_ANALYSIS_H
#define DATAMUNGE_GEOMETRY_LAPLACIAN_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Number of vertices of the demo curve. */
#define DATAMUNGE_GEOMETRY_LAPLACIAN_DEMO_VERTICES 41

/** @brief The demo path: noisy points, path adjacency, pins and noiseless reference. */
typedef struct datamunge_geometry_LaplacianCurveStudy {
  datamunge_geometry_Point2D vertices[DATAMUNGE_GEOMETRY_LAPLACIAN_DEMO_VERTICES];  /**< Noisy points, x = 0..40. */
  int neighbors[2 * (DATAMUNGE_GEOMETRY_LAPLACIAN_DEMO_VERTICES - 1)];             /**< Flattened adjacency rows. */
  size_t neighbor_offsets[DATAMUNGE_GEOMETRY_LAPLACIAN_DEMO_VERTICES + 1];          /**< Row i is [offsets[i], offsets[i+1]). */
  char fixed[DATAMUNGE_GEOMETRY_LAPLACIAN_DEMO_VERTICES];                          /**< Pin flags (endpoints only). */
  datamunge_geometry_Point2D reference[DATAMUNGE_GEOMETRY_LAPLACIAN_DEMO_VERTICES]; /**< Noiseless (x, 8 sin(x / 6)). */
} datamunge_geometry_LaplacianCurveStudy;

/** @brief Fills the demo curve: interior y values get uniform [-3, 3) noise from a
 *         MersenneTwister32 seeded with 42 (datamunge_random_uniform over its source).
 *  @param out Receives the study. */
DATAMUNGE_C_API void datamunge_geometry_laplacian_demo_curve(datamunge_geometry_LaplacianCurveStudy* out);

/** @brief Mean over pairs of squared Euclidean differences, accumulated in long double.
 *  @param observed Points.  @param n Their number.  @param reference Matched points.  @param m Their number.
 *  @param out Receives the mean.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Laplacian point MSE shape", "Laplacian point MSE
 *          finite data"); DATAMUNGE_OVERFLOW ("Laplacian point MSE range"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_laplacian_point_mse(const datamunge_geometry_Point2D* observed,
                                                                        size_t n,
                                                                        const datamunge_geometry_Point2D* reference,
                                                                        size_t m, long double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_LAPLACIAN_ANALYSIS_H */
