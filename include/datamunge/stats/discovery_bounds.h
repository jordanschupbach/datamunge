/** @file discovery_bounds.h
 *  @brief Storey q-values at fixed thresholds and closed-testing Simes lower bounds on the number
 *         of true discoveries.
 *
 *  C++: datamunge/stats/discovery_bounds.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_DISCOVERY_BOUNDS_H
#define DATAMUNGE_STATS_DISCOVERY_BOUNDS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Storey q-values for each of @p k thresholds.
 *  @param p @p n p-values in [0, 1].
 *  @param thresholds @p k thresholds lambda in [0, 1).
 *  @param add_one Nonzero to add one to the count of p-values above lambda.
 *  @param null_fractions Receives @p k estimated null fractions (capped at one).
 *  @param q_values Receives k * n q-values, row t holding the q-values for threshold t in
 *         hypothesis order.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("discovery inference: p-values must be in
 *          [0,1]", "Storey q-values: p-values and thresholds must be nonempty", "Storey q-values:
 *          threshold must be in [0,1)") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_storey_qvalues(const double* p, size_t n, const double* thresholds,
                                                               size_t k, int add_one, double* null_fractions,
                                                               double* q_values);

/** @brief Simes closed-testing state; borrows the p-values. */
typedef struct datamunge_stats_SimesDiscoveryBounds {
  const double* p;          /**< Borrowed p-values in hypothesis order. */
  size_t size;              /**< Number of p-values. */
  double alpha;             /**< Simultaneous error probability. */
  size_t nonrejected_size;  /**< Largest intersection that passes its local Simes test. */
} datamunge_stats_SimesDiscoveryBounds;

/** @brief Validates @p p and @p alpha and computes the largest locally nonrejected intersection.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("discovery inference: p-values must be in
 *          [0,1]", "Simes discovery bounds: alpha must be in (0,1)") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_SimesDiscoveryBounds_init(const double* p, size_t n, double alpha,
                                                                          datamunge_stats_SimesDiscoveryBounds* out);

/** @brief Lower (1 - alpha) confidence bound on the true discoveries among @p k hypotheses.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("Simes discovery bounds: invalid subset
 *          indices" for out-of-range or repeated indices) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_SimesDiscoveryBounds_lower_bound(
    const datamunge_stats_SimesDiscoveryBounds* self, const size_t* indices, size_t k, size_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DISCOVERY_BOUNDS_H */
