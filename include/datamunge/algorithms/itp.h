/** @file itp.h
 *  @brief ITP (interpolate, truncate, project) bracketing root finder with candidate records.
 *
 *  Working arithmetic is long double. Each projected trial interpolates by regula falsi (with
 *  scaled weights), truncates towards the centre by kappa1 width^2 (kappa1 = 0.2 / initial width)
 *  and projects into the band of radius x_tolerance 2^(n_max - j) - width / 2 around the centre;
 *  the final candidate is the overflow-safe midpoint.
 *
 *  C++: datamunge/algorithms/itp.hpp wraps this API.
 *
 *  Reference: Oliveira and Takahashi (2020), An enhancement of the bisection method average
 *  performance preserving minmax optimality, ACM TOMS 47(1).
 */
#ifndef DATAMUNGE_ALGORITHMS_ITP_H
#define DATAMUNGE_ALGORITHMS_ITP_H

#include <datamunge/algorithms/root_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Callback: writes f(x) to *out; a non-OK status stops the search and is returned. */
typedef datamunge_status (*datamunge_algorithms_ItpFunction)(void* context, double x, double* out);

/** @brief Stopping reason. */
typedef enum datamunge_algorithms_ItpStop {
  DATAMUNGE_ALGORITHMS_ITP_NO_BRACKET = 0,       /**< Same-sign nonzero endpoint values. */
  DATAMUNGE_ALGORITHMS_ITP_ENDPOINT = 1,         /**< Zero at an initial endpoint. */
  DATAMUNGE_ALGORITHMS_ITP_EXACT_VALUE = 2,      /**< Zero at a candidate. */
  DATAMUNGE_ALGORITHMS_ITP_RESIDUAL = 3,         /**< Residual tolerance passed. */
  DATAMUNGE_ALGORITHMS_ITP_INTERVAL = 4,         /**< Midpoint radius within x_tolerance. */
  DATAMUNGE_ALGORITHMS_ITP_ITERATION_LIMIT = 5,  /**< Projection-trial budget exhausted. */
  DATAMUNGE_ALGORITHMS_ITP_PROJECTION_LIMIT = 6, /**< Projection bound exhausted. */
  DATAMUNGE_ALGORITHMS_ITP_STAGNATION = 7        /**< No interior midpoint remained. */
} datamunge_algorithms_ItpStop;

/** @brief Controls. */
typedef struct datamunge_algorithms_ItpOptions {
  double x_tolerance;        /**< Positive finite coordinate tolerance (C++ default 1e-10). */
  double residual_tolerance; /**< Nonnegative finite strict residual tolerance; zero disables. */
  int max_iterations;        /**< Nonnegative projection-trial cap (C++ default 100). */
  int extra_iterations;      /**< Nonnegative n0 added to the bisection count (C++ default 1). */
  size_t max_records;        /**< Candidate record cap (trace only); zero disables. */
} datamunge_algorithms_ItpOptions;

/** @brief One candidate evaluation. */
typedef struct datamunge_algorithms_ItpStep {
  int iteration;                 /**< Projection trials including this one (or completed, for the final midpoint). */
  bool projected;                /**< True for a projection trial, false for the final midpoint. */
  double lower;                  /**< Lower endpoint before the evaluation. */
  double upper;                  /**< Upper endpoint before the evaluation. */
  double f_lower;                /**< f(lower). */
  double f_upper;                /**< f(upper). */
  long double midpoint;          /**< Working-precision bracket centre (projected trials). */
  long double interpolated;      /**< Regula-falsi point (projected trials). */
  long double delta;             /**< Truncation amount (projected trials). */
  long double truncated;         /**< Truncated estimate (projected trials). */
  long double projection_radius; /**< Feasible radius capped at half-width (projected trials). */
  double x;                      /**< Evaluated coordinate. */
  double f_x;                    /**< f(x). */
  long double radius;            /**< Maximum distance from x to the endpoints. */
  bool rounding_adjusted;        /**< Interior fallback or outside the band after rounding. */
} datamunge_algorithms_ItpStep;

/** @brief Result, stop, bounds and terminal bracket. */
typedef struct datamunge_algorithms_ItpRun {
  datamunge_algorithms_RootResult result; /**< Legacy layout; iterations counts projection trials. */
  datamunge_algorithms_ItpStop stop;      /**< Stopping reason. */
  size_t evaluations;                     /**< All callback calls. */
  int bisection_bound;                    /**< Halvings making the initial half-width <= x_tolerance. */
  int projection_bound;                   /**< bisection_bound + extra_iterations. */
  double lower;                           /**< Terminal lower endpoint. */
  double upper;                           /**< Terminal upper endpoint. */
  long double radius;                     /**< Distance bound (infinity for no bracket). */
} datamunge_algorithms_ItpRun;

/** @brief Run and records. Release with datamunge_algorithms_ItpTrace_free(). */
typedef struct datamunge_algorithms_ItpTrace {
  datamunge_algorithms_ItpRun run;     /**< Run summary. */
  datamunge_algorithms_ItpStep* steps; /**< Library-allocated records. */
  size_t step_count;                   /**< Number of records. */
} datamunge_algorithms_ItpTrace;

/** @brief "no bracket", "endpoint", "zero callback", "residual", "interval", "iteration limit",
 *         "projection limit", "stagnation" or "unknown".
 *  @param stop The reason.
 *  @return A static string. */
DATAMUNGE_C_API const char* datamunge_algorithms_itp_stop_name(datamunge_algorithms_ItpStop stop);

/** @brief Releases @p trace's records and zeroes the list (NULL is allowed).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_ItpTrace_free(datamunge_algorithms_ItpTrace* trace);

/** @brief Runs ITP on [a, b] (either order).
 *  @param f Callback (NULL is rejected).
 *  @param context Its context.
 *  @param a Finite endpoint.
 *  @param b Finite endpoint.
 *  @param options Controls (max_records ignored).
 *  @param out Receives the run.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for invalid callback, endpoints or controls;
 *          DATAMUNGE_DOMAIN_ERROR for a nonfinite callback value; DATAMUNGE_OVERFLOW for nonfinite
 *          working arithmetic; DATAMUNGE_LENGTH_ERROR on exponent/count overflow; a callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_itp_run(datamunge_algorithms_ItpFunction f, void* context,
                                                              double a, double b,
                                                              datamunge_algorithms_ItpOptions options,
                                                              datamunge_algorithms_ItpRun* out);

/** @brief As datamunge_algorithms_itp_run(), recording every candidate (admitted before its call).
 *  @param f Callback.
 *  @param context Its context.
 *  @param a Finite endpoint.
 *  @param b Finite endpoint.
 *  @param options Controls.
 *  @param out Receives the trace; release with datamunge_algorithms_ItpTrace_free().
 *  @return As the run; DATAMUNGE_LENGTH_ERROR over max_records; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_itp_trace(datamunge_algorithms_ItpFunction f, void* context,
                                                                double a, double b,
                                                                datamunge_algorithms_ItpOptions options,
                                                                datamunge_algorithms_ItpTrace* out);

/** @brief Legacy ITP with x and residual tolerance @p tol and extra_iterations 1.
 *  @param f Callback.
 *  @param context Its context.
 *  @param a Finite endpoint.
 *  @param b Finite endpoint.
 *  @param tol Positive finite tolerance.
 *  @param max_iter Nonnegative projection-trial cap.
 *  @param out Receives the result.
 *  @return As datamunge_algorithms_itp_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_itp(datamunge_algorithms_ItpFunction f, void* context, double a,
                                                          double b, double tol, int max_iter,
                                                          datamunge_algorithms_RootResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ITP_H */
