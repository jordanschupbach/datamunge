/** @file muller.h
 *  @brief Real-variant Muller iteration with callback and proposal histories.
 *
 *  Three seeds are evaluated; each step fits the quadratic through the last three points in
 *  h = x - x2 (a, b, c = f(x2)), clamps a negative discriminant to zero, picks the larger-magnitude
 *  denominator b +/- sqrt(disc) (minus on ties) and proposes x2 - 2c / denominator.
 *
 *  C++: datamunge/algorithms/muller.hpp wraps this API.
 *
 *  Reference: Muller (1956), A method for solving algebraic equations using an automatic computer,
 *  MTAC 10(56).
 */
#ifndef DATAMUNGE_ALGORITHMS_MULLER_H
#define DATAMUNGE_ALGORITHMS_MULLER_H

#include <datamunge/algorithms/root_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Callback: writes f(x) to *out; a non-OK status stops the iteration and is returned. */
typedef datamunge_status (*datamunge_algorithms_MullerFunction)(void* context, double x, double* out);

/** @brief Termination reason. */
typedef enum datamunge_algorithms_MullerStop {
  DATAMUNGE_ALGORITHMS_MULLER_RESIDUAL = 0,         /**< |f| < tol. */
  DATAMUNGE_ALGORITHMS_MULLER_COINCIDENT_NODES = 1, /**< A required spacing is exactly zero. */
  DATAMUNGE_ALGORITHMS_MULLER_ZERO_DENOMINATOR = 2, /**< Both denominator choices are zero. */
  DATAMUNGE_ALGORITHMS_MULLER_ITERATION_LIMIT = 3   /**< Budget used, final residual failed. */
} datamunge_algorithms_MullerStop;

/** @brief Result and work. */
typedef struct datamunge_algorithms_MullerRun {
  datamunge_algorithms_RootResult result; /**< Legacy summary. */
  datamunge_algorithms_MullerStop stop;   /**< Termination reason. */
  size_t evaluations;                     /**< Callback calls. */
  size_t inspections;                     /**< Residual checks. */
  size_t updates;                         /**< Next-point assignments. */
  size_t clamped_discriminants;           /**< Negative discriminants replaced by zero. */
} datamunge_algorithms_MullerRun;

/** @brief One callback call. */
typedef struct datamunge_algorithms_MullerEvaluation {
  double x;     /**< Coordinate. */
  double value; /**< f(x). */
  bool initial; /**< One of the three seed calls. */
} datamunge_algorithms_MullerEvaluation;

/** @brief One residual check and proposal. */
typedef struct datamunge_algorithms_MullerStep {
  int legacy_iteration;     /**< One-based inspection, or max_iter at the final cap check. */
  bool at_limit;            /**< Final cap inspection. */
  double x[3];              /**< Current coordinates. */
  double f[3];              /**< Their values. */
  bool quadratic;           /**< Coefficients/discriminant produced. */
  double h0;                /**< x1 - x0. */
  double h1;                /**< x2 - x1. */
  double a;                 /**< Quadratic coefficient. */
  double b;                 /**< Linear coefficient. */
  double c;                 /**< f(x2). */
  double discriminant_raw;  /**< b^2 - 4ac. */
  double discriminant_used; /**< max(raw, 0). */
  bool clamped;             /**< Negative discriminant clamped. */
  double denominator;       /**< Chosen b +/- sqrt(disc). */
  double next;              /**< Proposed coordinate, or x2. */
  bool updated;             /**< Whether next was assigned and evaluated. */
} datamunge_algorithms_MullerStep;

/** @brief Controls, run and histories. Release with datamunge_algorithms_MullerTrace_free(). */
typedef struct datamunge_algorithms_MullerTrace {
  double initial[3];                                  /**< Seeds. */
  double tolerance;                                   /**< Tolerance. */
  int max_iterations;                                 /**< Budget. */
  datamunge_algorithms_MullerRun run;                 /**< Result and work. */
  datamunge_algorithms_MullerEvaluation* evaluations; /**< Library-allocated callback calls. */
  size_t evaluation_count;                            /**< Number of callback calls. */
  datamunge_algorithms_MullerStep* steps;             /**< Library-allocated inspections. */
  size_t step_count;                                  /**< Number of inspections. */
  size_t captured_entries;                            /**< 5 + callbacks + inspections. */
} datamunge_algorithms_MullerTrace;

/** @brief "residual", "coincident-nodes", "zero-denominator", "iteration-limit" or "unknown".
 *  @param stop The reason.
 *  @return A static string. */
DATAMUNGE_C_API const char* datamunge_algorithms_muller_stop_name(datamunge_algorithms_MullerStop stop);

/** @brief Releases @p trace's arrays and zeroes them (NULL is allowed).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MullerTrace_free(datamunge_algorithms_MullerTrace* trace);

/** @brief Runs Muller's method from three seeds.
 *  @param f Callback (NULL is rejected).
 *  @param context Its context.
 *  @param x0 Finite seed.
 *  @param x1 Finite seed.
 *  @param x2 Finite seed.
 *  @param tol Finite nonnegative strict residual tolerance.
 *  @param max_iter Update budget in [0, INT_MAX).
 *  @param out Receives the run.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for invalid callback, seeds or controls;
 *          DATAMUNGE_DOMAIN_ERROR for a nonfinite callback value; DATAMUNGE_OVERFLOW for nonfinite
 *          produced arithmetic; a callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_muller_run(datamunge_algorithms_MullerFunction f, void* context,
                                                                 double x0, double x1, double x2, double tol,
                                                                 int max_iter, datamunge_algorithms_MullerRun* out);

/** @brief As datamunge_algorithms_muller_run(), recording callbacks and inspections.
 *  @param f Callback.
 *  @param context Its context.
 *  @param x0 Finite seed.
 *  @param x1 Finite seed.
 *  @param x2 Finite seed.
 *  @param tol Finite nonnegative strict residual tolerance.
 *  @param max_iter Update budget in [0, INT_MAX).
 *  @param max_entries Cap on captured_entries; zero disables it.
 *  @param out Receives the trace; release with datamunge_algorithms_MullerTrace_free().
 *  @return As the run; DATAMUNGE_LENGTH_ERROR over the cap; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_muller_trace(datamunge_algorithms_MullerFunction f,
                                                                   void* context, double x0, double x1, double x2,
                                                                   double tol, int max_iter, size_t max_entries,
                                                                   datamunge_algorithms_MullerTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MULLER_H */
