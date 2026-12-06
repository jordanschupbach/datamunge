/** @file density_kernels.h
 *  @brief Shared Euclidean distance kernels for density clustering.
 */
#ifndef DATAMUNGE_STATS_DETAIL_DENSITY_KERNELS_H
#define DATAMUNGE_STATS_DETAIL_DENSITY_KERNELS_H

#include <datamunge/base/view.h>
#include <math.h>

/** @brief Squared Euclidean distance accumulated in feature order between two rows of points. */
static inline double density_squared_euclidean(datamunge_cmat_f64 points, size_t i, size_t j) {
  double sum = 0.0;
  for (size_t col = 0; col < points.cols; ++col) {
    const double diff = datamunge_cmat_f64_get(points, i, col) - datamunge_cmat_f64_get(points, j, col);
    sum += diff * diff;
  }
  return sum;
}

/** @brief Euclidean distance between two rows of points. */
static inline double density_euclidean(datamunge_cmat_f64 points, size_t i, size_t j) {
  return sqrt(density_squared_euclidean(points, i, j));
}

#endif
