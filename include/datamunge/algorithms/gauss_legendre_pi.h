/** @file gauss_legendre_pi.h
 *  @brief Fixed-count double Gauss-Legendre (AGM) pi iteration with work counts, stage
 *         histories and comparison against rounded pi references.
 *
 *  States start at a = 1, b = 1/sqrt(2), t = 1/4, p = 1; each stage sets a' = (a + b)/2,
 *  b' = sqrt(a b), t -= p (a - a')^2, p *= 2. The estimate is (a + b)^2 / (4 t).
 *
 *  C++: datamunge/algorithms/gauss_legendre_pi.hpp wraps this API (and implements
 *  gauss_legendre_pi() declared in pi_and_cordic.hpp).
 *
 *  Reference: Brent (1976), Fast multiple-precision evaluation of elementary functions, J. ACM 23(2).
 */
#ifndef DATAMUNGE_ALGORITHMS_GAUSS_LEGENDRE_PI_H
#define DATAMUNGE_ALGORITHMS_GAUSS_LEGENDRE_PI_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief AGM state. */
typedef struct datamunge_algorithms_GaussLegendreState {
  double a; /**< Arithmetic mean. */
  double b; /**< Geometric mean. */
  double t; /**< Correction accumulator. */
  double p; /**< Doubling weight. */
} datamunge_algorithms_GaussLegendreState;

/** @brief Arithmetic counts. */
typedef struct datamunge_algorithms_GaussLegendreWork {
  int square_roots;         /**< One initial sqrt plus one per stage. */
  int arithmetic_means;     /**< (a + b)/2 evaluations. */
  int geometric_means;      /**< sqrt(a b) evaluations. */
  int correction_updates;   /**< t updates. */
  int power_updates;        /**< p doublings. */
  int estimate_evaluations; /**< Estimate evaluations. */
} datamunge_algorithms_GaussLegendreWork;

/** @brief Fixed-count run. */
typedef struct datamunge_algorithms_GaussLegendreRun {
  double value;                                   /**< Final estimate. */
  int iterations;                                 /**< Stages executed. */
  datamunge_algorithms_GaussLegendreState initial; /**< Initial state. */
  datamunge_algorithms_GaussLegendreState final;   /**< Final state. */
  datamunge_algorithms_GaussLegendreWork work;     /**< Counts. */
  int first_unchanged_estimate;                   /**< First stage whose estimate equals the previous one, or -1. */
  int first_unchanged_mean_state;                 /**< First stage leaving a, b and t unchanged, or -1. */
} datamunge_algorithms_GaussLegendreRun;

/** @brief One stage. */
typedef struct datamunge_algorithms_GaussLegendreStep {
  int iteration;                                  /**< One-based stage. */
  datamunge_algorithms_GaussLegendreState before; /**< State before. */
  datamunge_algorithms_GaussLegendreState after;  /**< State after. */
  double correction;                              /**< p (a - a')^2. */
  double estimate;                                /**< Estimate from the after state. */
  bool estimate_changed;                          /**< Estimate differs from the previous one. */
  bool mean_state_changed;                        /**< One of a, b, t changed. */
} datamunge_algorithms_GaussLegendreStep;

/** @brief Run and stage history. Release with datamunge_algorithms_GaussLegendreTrace_free(). */
typedef struct datamunge_algorithms_GaussLegendreTrace {
  datamunge_algorithms_GaussLegendreRun run;    /**< The run. */
  datamunge_algorithms_GaussLegendreStep* steps; /**< One record per stage. */
  size_t step_count;                            /**< Number of stages. */
  size_t captured_records;                      /**< step_count + 1. */
} datamunge_algorithms_GaussLegendreTrace;

/** @brief Comparison with rounded pi references. */
typedef struct datamunge_algorithms_PiReferenceAccuracy {
  double rounded_reference;         /**< pi rounded to double. */
  long double wider_reference;      /**< pi rounded to long double. */
  double rounded_absolute_error;    /**< |value - rounded pi|. */
  long double wider_absolute_error; /**< |value - wider pi|. */
  long double rounded_ulp_offset;   /**< (value - rounded pi) / ulp(rounded pi). */
  double rounded_log10_error;       /**< log10 of the rounded error when positive. */
  long double wider_log10_error;    /**< log10 of the wider error when positive. */
  bool has_rounded_log_error;       /**< Rounded error is positive. */
  bool has_wider_log_error;         /**< Wider error is positive. */
  bool wider_has_more_bits;         /**< long double is wider than double. */
} datamunge_algorithms_PiReferenceAccuracy;

/** @brief Releases the steps of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GaussLegendreTrace_free(datamunge_algorithms_GaussLegendreTrace* trace);

/** @brief Largest supported stage count (DBL_MAX_EXP). */
DATAMUNGE_C_API int datamunge_algorithms_gauss_legendre_pi_limit(void);

/** @brief iterations + 1.
 *  @return DATAMUNGE_INVALID_ARGUMENT outside 0..limit. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gauss_legendre_pi_trace_records(int iterations, size_t* out);

/** @brief Runs exactly @p iterations stages with change analysis.
 *  @return DATAMUNGE_INVALID_ARGUMENT outside 0..limit; DATAMUNGE_OVERFLOW on nonfinite used arithmetic. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gauss_legendre_pi_run(
    int iterations, datamunge_algorithms_GaussLegendreRun* out);

/** @brief Runs and records every stage (max_records 0 disables the quota).
 *  @return As datamunge_algorithms_gauss_legendre_pi_run(); DATAMUNGE_LENGTH_ERROR over the quota; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gauss_legendre_pi_trace(
    int iterations, size_t max_records, datamunge_algorithms_GaussLegendreTrace* out);

/** @brief Estimate after max(0, iterations) stages.
 *  @return DATAMUNGE_INVALID_ARGUMENT above the limit; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gauss_legendre_pi(int iterations, double* out);

/** @brief Compares a finite candidate with the rounded pi references.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a nonfinite candidate; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pi_reference_accuracy(
    double value, datamunge_algorithms_PiReferenceAccuracy* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GAUSS_LEGENDRE_PI_H */
