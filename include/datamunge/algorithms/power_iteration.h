/** @file power_iteration.h
 *  @brief Seeded or explicitly initialized dense power iteration with per-step products and
 *         iterates.
 *
 *  Matrices are given as row pointers with per-row widths, so ragged input is reported as in C++.
 *
 *  C++: datamunge/algorithms/power_iteration.hpp wraps this API (datamunge::algorithms::
 *  power_iteration, power_iteration_run, power_iteration_from, power_iteration_trace).
 *
 *  Reference: Golub and Van Loan, Matrix Computations, 4th ed., 2013, chapter 7.
 */
#ifndef DATAMUNGE_ALGORITHMS_POWER_ITERATION_H
#define DATAMUNGE_ALGORITHMS_POWER_ITERATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Iteration and history caps; zero disables each (C++ defaults: 1000000, 1000000). */
typedef struct datamunge_algorithms_PowerIterationOptions {
  size_t max_iterations;    /**< Maximum requested iterations. */
  size_t max_trace_entries; /**< n initial entries plus 3n + 1 per attempt. */
} datamunge_algorithms_PowerIterationOptions;

/** @brief Final pair and work counts. Release with datamunge_algorithms_PowerIterationRun_free(). */
typedef struct datamunge_algorithms_PowerIterationRun {
  double value;           /**< Final Rayleigh value (0 for an empty matrix). */
  double* vector;         /**< Final normalized iterate (n entries; NULL when n is 0). */
  size_t n;               /**< Dimension. */
  double residual_norm;   /**< hypot norm of A v - value v. */
  size_t attempts;        /**< Products considered for normalization. */
  size_t accepted;        /**< Successful normalizations. */
  size_t matvec_calls;    /**< Dense products, including the final one. */
  size_t scalar_products; /**< Multiply-add terms in those products. */
  bool tiny_product;      /**< Whether a product norm below 1e-18 stopped iteration. */
} datamunge_algorithms_PowerIterationRun;

/** @brief One product and normalization; its vectors are in trace->step_vectors at
 *         [3k n, 3k n + n) (before), [(3k+1) n, ...) (product) and [(3k+2) n, ...) (after). */
typedef struct datamunge_algorithms_PowerIterationStep {
  size_t iteration;       /**< Zero-based attempt. */
  double product_norm;    /**< sqrt(sum product_i^2). */
  double rayleigh_before; /**< dot(before, product). */
  double residual_before; /**< hypot norm of product - rayleigh_before * before. */
  bool sign_flipped;      /**< Whether negation aligned the new iterate. */
  bool accepted;          /**< False when product_norm < 1e-18 stopped iteration. */
} datamunge_algorithms_PowerIterationStep;

/** @brief Run, normalized start and steps. Release with datamunge_algorithms_PowerIterationTrace_free(). */
typedef struct datamunge_algorithms_PowerIterationTrace {
  datamunge_algorithms_PowerIterationRun run;     /**< Final pair and counts. */
  double* initial;                                /**< Normalized start (run.n entries). */
  datamunge_algorithms_PowerIterationStep* steps; /**< Attempts in order. */
  size_t step_count;                              /**< Number of attempts. */
  double* step_vectors;                           /**< 3 n entries per step. */
} datamunge_algorithms_PowerIterationTrace;

/** @brief Power iteration from a SplitMix64-seeded start (coordinates (z % 2000)/1000 - 1).
 *  @param rows Matrix row pointers.
 *  @param widths Row widths.
 *  @param n Number of rows (the dimension).
 *  @param iterations Requested updates (nonnegative; C++ default 300).
 *  @param seed SplitMix seed (C++ default 0x9E3779B97F4A7C15).
 *  @param options Caps (history cap unused).
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("power negative iterations", "power nonsquare",
 *          "power nonfinite input"); DATAMUNGE_LENGTH_ERROR ("power iteration cap");
 *          DATAMUNGE_OVERFLOW ("power iteration nonfinite arithmetic", "power product count",
 *          "power scalar count"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_power_iteration_run(
    const double* const* rows, const size_t* widths, size_t n, int iterations, uint64_t seed,
    datamunge_algorithms_PowerIterationOptions options, datamunge_algorithms_PowerIterationRun* out);

/** @brief Power iteration from an explicit start vector (normalized once).
 *  @param rows Matrix row pointers.
 *  @param widths Row widths.
 *  @param n Number of rows.
 *  @param start Start vector.
 *  @param start_size Its length (must equal @p n).
 *  @param iterations Requested updates.
 *  @param options Caps.
 *  @param out Receives the run (zeroed on failure).
 *  @return As power_iteration_run, plus DATAMUNGE_INVALID_ARGUMENT ("power initial shape",
 *          "power initial finite", "power zero initial vector"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_power_iteration_from(
    const double* const* rows, const size_t* widths, size_t n, const double* start, size_t start_size,
    int iterations, datamunge_algorithms_PowerIterationOptions options, datamunge_algorithms_PowerIterationRun* out);

/** @brief As datamunge_algorithms_power_iteration_from(), recording every attempt.
 *  @param rows Matrix row pointers.
 *  @param widths Row widths.
 *  @param n Number of rows.
 *  @param start Start vector.
 *  @param start_size Its length.
 *  @param iterations Requested updates.
 *  @param options Caps.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As power_iteration_from, plus DATAMUNGE_LENGTH_ERROR ("power history cap",
 *          "power history size"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_power_iteration_trace(
    const double* const* rows, const size_t* widths, size_t n, const double* start, size_t start_size,
    int iterations, datamunge_algorithms_PowerIterationOptions options,
    datamunge_algorithms_PowerIterationTrace* out);

/** @brief Releases a run and zeroes it (NULL is ignored).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_PowerIterationRun_free(datamunge_algorithms_PowerIterationRun* run);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_PowerIterationTrace_free(datamunge_algorithms_PowerIterationTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_POWER_ITERATION_H */
