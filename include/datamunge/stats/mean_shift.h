/** @file mean_shift.h
 *  @brief Gaussian mean-shift mode seeking and clustering by converged endpoints.
 *
 *  Every observation starts a trajectory of Gaussian posterior-mean shifts (long double
 *  working precision). At a stationary point with positive log-density curvature, the
 *  trajectory escapes along the top eigenvector of the curvature matrix. Endpoints are ranked
 *  by (converged, log density), descending and stable, and merged greedily within
 *  merge_tolerance * bandwidth of a representative.
 *
 *  C++: datamunge/stats/mean_shift.hpp wraps this API.
 *
 *  Reference: K. Fukunaga and L. Hostetler (1975), IEEE Trans. Information Theory 21(1);
 *  Y. Cheng (1995), IEEE TPAMI 17(8); D. Comaniciu and P. Meer (2002), IEEE TPAMI 24(5).
 */
#ifndef DATAMUNGE_STATS_MEAN_SHIFT_H
#define DATAMUNGE_STATS_MEAN_SHIFT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Mean-shift settings (C++ defaults: 300, 1e-8, 1e-3). */
typedef struct datamunge_stats_MeanShiftOptions {
  size_t max_iterations;  /**< Maximum updates per starting observation (positive). */
  double tolerance;       /**< Convergence displacement as a fraction of bandwidth, in (0, 1). */
  double merge_tolerance; /**< Merge distance as a fraction of bandwidth (finite, >= 0). */
} datamunge_stats_MeanShiftOptions;

/** @brief Library-owned fit; release with datamunge_stats_MeanShiftFit_free(). */
typedef struct datamunge_stats_MeanShiftFit {
  size_t mode_count;    /**< Number of modes (rows of @p modes). */
  size_t dimension;     /**< Columns of @p modes. */
  double* modes;        /**< mode_count x dimension, row-major. */
  double* log_density;  /**< Normalized Gaussian kernel log density per mode. */
  size_t n;             /**< Observations. */
  size_t* labels;       /**< Mode row reached from each observation. */
  uint8_t* converged;   /**< 1 when the trajectory reached a mode within tolerance. */
  size_t* iterations;   /**< Updates taken by each trajectory. */
} datamunge_stats_MeanShiftFit;

/** @brief Releases a fit and zeroes it (NULL is accepted).  @param fit The fit. */
DATAMUNGE_C_API void datamunge_stats_MeanShiftFit_free(datamunge_stats_MeanShiftFit* fit);

/** @brief Fits Gaussian mean shift.
 *  @param observations n x d finite observations (n, d > 0).
 *  @param bandwidth Positive finite Gaussian bandwidth.
 *  @param options Settings.
 *  @param out Receives the fit (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("mean shift: invalid observations,
 *          bandwidth or tolerances"); DATAMUNGE_OVERFLOW ("mean shift: every standardized kernel
 *          distance overflowed", "mean shift: output exceeds finite reporting range");
 *          DATAMUNGE_LENGTH_ERROR ("mean shift: curvature exceeds dense storage capacity");
 *          DATAMUNGE_RUNTIME_ERROR (eigensolver); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_mean_shift(datamunge_cmat_f64 observations, double bandwidth,
                                                                const datamunge_stats_MeanShiftOptions* options,
                                                                datamunge_stats_MeanShiftFit* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MEAN_SHIFT_H */
