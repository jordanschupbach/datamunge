/** @file miser.h
 *  @brief Checked recursive stratified (MISER) integration with pilot and leaf sample history.
 *
 *  Uses an xorshift13/7/17 stream (top 53 bits to [0,1)), 10 percent pilots (minimum 16),
 *  the midpoint axis minimizing the sum of pilot population SDs, and proportional allocation
 *  of the remaining budget clamped to at least 32 per half. Budgets below 64 are plain leaves.
 *
 *  C++: datamunge/algorithms/miser.hpp wraps this API (miser_integrate, miser_trace,
 *  miser_gaussian, miser_gaussian_integral, miser_gaussian_comparison).
 *
 *  Reference: Press and Farrar (1990), Recursive stratified sampling for multidimensional
 *  Monte Carlo integration, Computers in Physics 4, 190-195.
 */
#ifndef DATAMUNGE_ALGORITHMS_MISER_H
#define DATAMUNGE_ALGORITHMS_MISER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Integrand: writes f(point) to @p value; a non-OK status aborts the integration. */
typedef datamunge_status (*datamunge_algorithms_MiserFunction)(const double* point, size_t dim, void* user,
                                                                double* value);

/** @brief Integral estimate and native plug-in variance. */
typedef struct datamunge_algorithms_MiserResult {
  double value;    /**< Estimated integral. */
  double variance; /**< Clipped plug-in variance estimate. */
} datamunge_algorithms_MiserResult;

/** @brief One callback evaluation (coordinates at trace->points[index * dim]). */
typedef struct datamunge_algorithms_MiserSample {
  size_t node;  /**< Preorder recursion-node id. */
  bool pilot;   /**< Whether the sample was an allocation pilot. */
  double value; /**< Returned finite value. */
} datamunge_algorithms_MiserSample;

/** @brief One recursion call (bounds at trace->node_bounds[index * 2 * dim], lower then upper). */
typedef struct datamunge_algorithms_MiserNode {
  long calls;             /**< Requested evaluations. */
  long pilot_calls;       /**< Pilot evaluations, zero for a leaf. */
  size_t split_dimension; /**< Split axis (0 for a leaf). */
  double left_sd;         /**< Selected left-half pilot SD. */
  double right_sd;        /**< Selected right-half pilot SD. */
  long left_calls;        /**< Left budget, zero for a leaf. */
  long right_calls;       /**< Right budget, zero for a leaf. */
  datamunge_algorithms_MiserResult result; /**< Region estimate. */
} datamunge_algorithms_MiserNode;

/** @brief Sample and allocation history. Release with datamunge_algorithms_MiserTrace_free(). */
typedef struct datamunge_algorithms_MiserTrace {
  size_t dim;                              /**< Dimension d. */
  datamunge_algorithms_MiserResult result; /**< Final estimate. */
  datamunge_algorithms_MiserNode* nodes;   /**< Preorder region records. */
  double* node_bounds;                     /**< 2 * d bounds per node. */
  size_t node_count;                       /**< Number of nodes. */
  datamunge_algorithms_MiserSample* samples; /**< Callback order, pilots and leaves. */
  double* points;                          /**< d coordinates per sample. */
  size_t sample_count;                     /**< Number of samples (= evaluations). */
  size_t evaluations;                      /**< Callback evaluations. */
  size_t captured_entries;                 /**< Admitted capture units (2d + nodes(1+2d) + samples(1+d)). */
} datamunge_algorithms_MiserTrace;

/** @brief Integrates @p f over the box [lower, upper] with exactly @p calls evaluations.
 *  @param f Integrand.
 *  @param user Passed to @p f.
 *  @param lower d finite lower bounds.
 *  @param upper d finite strictly higher bounds.
 *  @param dim d, at least 1.
 *  @param calls Budget, at least 2.
 *  @param seed Xorshift seed; zero uses 0x2545F4914F6CDD1D.
 *  @param out Receives the estimate.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("MISER: nonempty matching box and at least two calls
 *          required", "MISER: finite increasing bounds required"); DATAMUNGE_OVERFLOW ("MISER: unrepresentable
 *          box volume", "MISER: region volume unrepresentable", "MISER: squared callback overflow", "MISER: pilot
 *          statistics overflow", "MISER: result statistics overflow"); DATAMUNGE_DOMAIN_ERROR ("MISER: nonfinite
 *          callback result"); or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_miser_integrate(datamunge_algorithms_MiserFunction f, void* user,
                                                                      const double* lower, const double* upper,
                                                                      size_t dim, long calls, uint64_t seed,
                                                                      datamunge_algorithms_MiserResult* out);

/** @brief The same integration with its complete history.
 *  @param f Integrand.
 *  @param user Passed to @p f.
 *  @param lower Lower bounds.
 *  @param upper Upper bounds.
 *  @param dim d.
 *  @param calls Budget.
 *  @param seed Seed.
 *  @param max_entries Capture cap; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_miser_integrate(), plus DATAMUNGE_LENGTH_ERROR ("MISER: capture quota
 *          exceeded") and DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_miser_trace(datamunge_algorithms_MiserFunction f, void* user,
                                                                  const double* lower, const double* upper, size_t dim,
                                                                  long calls, uint64_t seed, size_t max_entries,
                                                                  datamunge_algorithms_MiserTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MiserTrace_free(datamunge_algorithms_MiserTrace* trace);

/** @brief One MISER-versus-plain comparison summary. */
typedef struct datamunge_algorithms_MiserComparison {
  long calls;       /**< Calls per run. */
  int replicates;   /**< Replicate count. */
  double miser_rms; /**< MISER RMS error against the exact integral. */
  double plain_rms; /**< Plain Monte Carlo (MT19937-64 seed 1000+r) RMS error. */
} datamunge_algorithms_MiserComparison;

/** @brief exp(-200((x-.5)^2 + (y-.5)^2)).
 *  @param point Two coordinates.
 *  @param size Must be 2.
 *  @param out Receives the value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("miser_gaussian: two finite coordinates required"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_miser_gaussian(const double* point, size_t size, double* out);

/** @brief pi/200 erf(sqrt(50))^2, the Gaussian's integral over the unit square.
 *  @return The integral. */
DATAMUNGE_C_API double datamunge_algorithms_miser_gaussian_integral(void);

/** @brief Replicated comparison of MISER (seeds 1..r) and plain sampling (MT19937-64 seed 1000+s,
 *  high-53-bit uniforms) on the Gaussian.
 *  @param budgets Per-run calls, each at least 2.
 *  @param count Number of budgets.
 *  @param replicates Replicates, in [1, 10000].
 *  @param out Buffer of @p count summaries.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("miser_gaussian_comparison: positive replicates required",
 *          "miser_gaussian_comparison: at least two calls required"); DATAMUNGE_LENGTH_ERROR
 *          ("miser_gaussian_comparison: replicate cap exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_miser_gaussian_comparison(
    const long* budgets, size_t count, int replicates, datamunge_algorithms_MiserComparison* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MISER_H */
