/** @file kernel_density.h
 *  @brief Gaussian kernel density estimates (optionally reflected at a support endpoint) and
 *         Sheather-Jones and least-squares cross-validation bandwidth selectors.
 *
 *  The estimator is stateless in C: every call takes the kernel centers, the bandwidth and an
 *  optional boundary (NULL for none).
 *
 *  C++: datamunge/stats/kernel_density.hpp wraps this API (GaussianKernelDensity,
 *  kde_sheather_jones_bandwidth, kde_lscv_bandwidth).
 */
#ifndef DATAMUNGE_STATS_KERNEL_DENSITY_H
#define DATAMUNGE_STATS_KERNEL_DENSITY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A known support endpoint used for reflection (C++ KdeBoundary). */
typedef struct datamunge_stats_KdeBoundary {
  double location; /**< Endpoint in observation units. */
  int lower;       /**< Nonzero for support [location, inf), zero for (-inf, location]. */
} datamunge_stats_KdeBoundary;

/** @brief Validates an estimator (the C++ GaussianKernelDensity constructor checks).
 *  @param sample Kernel centers.  @param n Their number (at least one).
 *  @param bandwidth Kernel standard deviation.
 *  @param boundary Support endpoint, or NULL.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (sample checks, "kernel density: bandwidth must be
 *          positive and finite", "kernel density: boundary must be finite", "kernel density:
 *          observation outside the support"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_gaussian_kde_check(const double* sample, size_t n, double bandwidth,
                                                                    const datamunge_stats_KdeBoundary* boundary);

/** @brief Density at @p value (0 at infinity and outside the support); inputs must pass the check.
 *  @param sample Kernel centers.  @param n Their number.  @param bandwidth Kernel standard deviation.
 *  @param boundary Support endpoint, or NULL.  @param value The point.  @param out Receives the density.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("kernel density: invalid coordinate") for NaN. */
DATAMUNGE_C_API datamunge_status datamunge_stats_gaussian_kde_density(const double* sample, size_t n, double bandwidth,
                                                                      const datamunge_stats_KdeBoundary* boundary,
                                                                      double value, double* out);

/** @brief Probability of [lower, upper] clamped to [0, 1]; inputs must pass the check.
 *  @param sample Kernel centers.  @param n Their number.  @param bandwidth Kernel standard deviation.
 *  @param boundary Support endpoint, or NULL.  @param lower Lower end.  @param upper Upper end.
 *  @param out Receives the probability.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("kernel density: invalid interval") unless lower <= upper. */
DATAMUNGE_C_API datamunge_status datamunge_stats_gaussian_kde_probability(const double* sample, size_t n,
                                                                          double bandwidth,
                                                                          const datamunge_stats_KdeBoundary* boundary,
                                                                          double lower, double upper, double* out);

/** @brief Sheather-Jones solve-the-equation plug-in bandwidth (two-stage Gaussian pilots).
 *  @param sample At least two finite observations.  @param n Their number.  @param out Receives the bandwidth.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (sample checks, spread or pilot failures),
 *          DATAMUNGE_OVERFLOW ("kernel density: selected bandwidth out of range"), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kde_sheather_jones_bandwidth(const double* sample, size_t n,
                                                                              double* out);

/** @brief Result of least-squares cross-validation (C++ KdeLscvResult). */
typedef struct datamunge_stats_KdeLscvResult {
  double bandwidth; /**< Selected kernel standard deviation, in sample units. */
  double objective; /**< Integrated squared density minus twice the leave-one-out mean. */
  int at_boundary;  /**< Nonzero when the selection is at a search endpoint. */
} datamunge_stats_KdeLscvResult;

/** @brief Least-squares cross-validation bandwidth over a log grid with bisection refinement.
 *  @param sample At least two finite observations.  @param n Their number.
 *  @param range Search interval {lower, upper} in sample units, or NULL for the default.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW, or the bisection errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kde_lscv_bandwidth(const double* sample, size_t n,
                                                                    const double* range,
                                                                    datamunge_stats_KdeLscvResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_KERNEL_DENSITY_H */
