/** @file nth_root.h
 *  @brief Principal n-th root by Newton's method x' = ((n-1)x + a/x^(n-1))/n with a power-of-two
 *         seed, repeated-multiplication powers (long-double fallback) for n <= 64 and a
 *         logarithmic seed and ratio for n > 64, with per-update traces.
 *
 *  C++: datamunge/algorithms/nth_root.hpp wraps this API (nth_root, nth_root_run, nth_root_trace,
 *  nth_root_demo_study).
 */
#ifndef DATAMUNGE_ALGORITHMS_NTH_ROOT_H
#define DATAMUNGE_ALGORITHMS_NTH_ROOT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Controls. */
typedef struct datamunge_algorithms_NthRootOptions {
  int max_iterations;        /**< Update cap in [0, INT_MAX). */
  double relative_tolerance; /**< Consecutive-state stop threshold (0 disables). */
  size_t max_trace_entries;  /**< History cap 4 + updates; zero disables it. */
} datamunge_algorithms_NthRootOptions;

/** @brief The defaults {100, 1e-15, 1000000}.  @return The options. */
DATAMUNGE_C_API datamunge_algorithms_NthRootOptions datamunge_algorithms_nth_root_default_options(void);

/** @brief Final state, routes and work. */
typedef struct datamunge_algorithms_NthRootRun {
  double value;                 /**< Final state. */
  double initial;               /**< Initial state. */
  double mantissa;              /**< frexp mantissa. */
  int exponent;                 /**< frexp exponent. */
  size_t updates;               /**< Newton updates. */
  size_t power_multiplications; /**< Power-loop multiplications. */
  size_t widened_updates;       /**< Long-double fallback updates. */
  size_t log_ratio_updates;     /**< Logarithmic-ratio updates. */
  bool log_seed;                /**< Logarithmic seed (n > 64). */
  bool converged;               /**< Tolerance met or exact shortcut. */
  bool identity_shortcut;       /**< n == 1. */
  bool zero_shortcut;           /**< a == 0 and n > 1. */
} datamunge_algorithms_NthRootRun;

/** @brief One update. */
typedef struct datamunge_algorithms_NthRootStep {
  double before;                /**< State before. */
  double power;                 /**< Double power (if available). */
  bool power_available;         /**< Positive finite double power. */
  long double ratio;            /**< a / x^(n-1) used. */
  double after;                 /**< Next state. */
  double relative_change;       /**< |after - before| / |after|. */
  size_t power_multiplications; /**< Multiplications in this update. */
  bool widened;                 /**< Long-double fallback. */
  bool log_ratio;               /**< Logarithmic ratio. */
} datamunge_algorithms_NthRootStep;

/** @brief Update history. Release with datamunge_algorithms_NthRootTrace_free(). */
typedef struct datamunge_algorithms_NthRootTrace {
  datamunge_algorithms_NthRootRun run;     /**< Result. */
  datamunge_algorithms_NthRootStep* steps; /**< run.updates steps. */
  size_t captured_entries;                 /**< 4 + updates. */
} datamunge_algorithms_NthRootTrace;

/** @brief Computes the root.
 *  @param a Finite nonnegative radicand.  @param n Positive degree.  @param options Controls.
 *  @param out Receives the run.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("nth root: complete finite nonnegative/positive controls
 *          required"); DATAMUNGE_OVERFLOW ("nth root: invalid seed", "nth root: nonfinite/zero ratio or state");
 *          DATAMUNGE_LENGTH_ERROR ("nth root: multiplication count geometry"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nth_root_run(double a, int n,
                                                                   datamunge_algorithms_NthRootOptions options,
                                                                   datamunge_algorithms_NthRootRun* out);

/** @brief Computes the root with every update.
 *  @param a Radicand.  @param n Degree.  @param options Controls.  @param out Receives the trace (zeroed on failure).
 *  @return As run(), plus DATAMUNGE_LENGTH_ERROR ("nth root: capture base", "nth root: capture quota") and
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nth_root_trace(double a, int n,
                                                                     datamunge_algorithms_NthRootOptions options,
                                                                     datamunge_algorithms_NthRootTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_NthRootTrace_free(datamunge_algorithms_NthRootTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NTH_ROOT_H */
