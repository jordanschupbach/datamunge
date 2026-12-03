/** @file borwein_pi.h
 *  @brief Borwein's quartic pi iteration in double precision, with per-update diagnostics and
 *         Brent's exact-arithmetic error-bound model.
 *
 *  C++: datamunge/algorithms/borwein_pi.hpp wraps this API (datamunge::algorithms::borwein_pi,
 *  borwein_pi_sequence, borwein_pi_trace, borwein_pi_log10_error_bound).
 *
 *  The iteration stops at the first update that leaves the stored inverse-pi value unchanged.
 *  Negative iteration counts are clamped to zero.
 *
 *  References: J. M. Borwein and P. B. Borwein (1987), Pi and the AGM, Iteration 5.3;
 *  R. P. Brent, The Borwein Brothers, Pi and the AGM, https://arxiv.org/abs/1802.07558.
 */
#ifndef DATAMUNGE_ALGORITHMS_BORWEIN_PI_H
#define DATAMUNGE_ALGORITHMS_BORWEIN_PI_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief How the next y is evaluated in floating point. */
typedef enum datamunge_algorithms_BorweinEvaluation {
  DATAMUNGE_ALGORITHMS_BORWEIN_DIRECT = 0,      /**< (1-r)/(1+r), r = (1-y^4)^(1/4). */
  DATAMUNGE_ALGORITHMS_BORWEIN_RATIONALISED = 1 /**< y^4/((1+r)(1+r+r^2+r^3)). */
} datamunge_algorithms_BorweinEvaluation;

/** @brief One completed quartic update. */
typedef struct datamunge_algorithms_BorweinStep {
  int iteration;            /**< One-based update number. */
  double previous_y;        /**< y before the update. */
  double y_fourth;          /**< previous_y^4. */
  double fourth_root;       /**< (1 - y_fourth)^(1/4). */
  double y;                 /**< Updated y. */
  double inverse_pi;        /**< Updated approximation a of 1/pi. */
  double estimate;          /**< 1 / inverse_pi. */
  double scale;             /**< 2^(2k+3), k = iteration - 1. */
  double correction;        /**< scale * y * (1 + y + y^2). */
  bool unchanged;           /**< The update left a unchanged (the iteration stops here). */
  bool root_rounded_to_one; /**< fourth_root is exactly 1 although y_fourth > 0. */
} datamunge_algorithms_BorweinStep;

/** @brief Seed, updates and stopping information. Release with datamunge_algorithms_BorweinTrace_free(). */
typedef struct datamunge_algorithms_BorweinTrace {
  datamunge_algorithms_BorweinEvaluation evaluation; /**< Evaluation mode used. */
  int requested_iterations;  /**< max(0, iterations). */
  int iterations_performed;  /**< Completed updates. */
  double initial_y;          /**< sqrt(2) - 1. */
  double initial_inverse_pi; /**< 6 - 4 sqrt(2). */
  double initial_estimate;   /**< 1 / initial_inverse_pi. */
  double estimate;           /**< Final estimate. */
  bool stagnated;            /**< An update left a unchanged. */
  datamunge_algorithms_BorweinStep* steps; /**< Completed updates (library-allocated). */
  size_t step_count;         /**< Number of steps. */
} datamunge_algorithms_BorweinTrace;

/** @brief Pi estimate after at most @p iterations direct updates.
 *  @param iterations Maximum updates (negative means zero).
 *  @param out Receives the estimate.
 *  @return DATAMUNGE_OK, or DATAMUNGE_OVERFLOW ("Borwein scale exponent exceeds int", "Borwein scale
 *          exceeds double", "Borwein state is not positive finite"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_borwein_pi(int iterations, double* out);

/** @brief Seed and successive direct-mode estimates, padded with the plateau value after stagnation.
 *  @param iterations Requested updates (negative means zero).
 *  @param values Receives max(0, iterations) + 1 estimates (caller buffer).
 *  @return DATAMUNGE_OK, or DATAMUNGE_OVERFLOW as datamunge_algorithms_borwein_pi(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_borwein_pi_sequence(int iterations, double* values);

/** @brief Records every update up to the first plateau.
 *  @param iterations Maximum updates (negative means zero).
 *  @param evaluation A datamunge_algorithms_BorweinEvaluation value (passed as int so that any
 *                    value can be validated).
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("unknown Borwein evaluation mode");
 *          DATAMUNGE_OVERFLOW as datamunge_algorithms_borwein_pi(); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_borwein_pi_trace(int iterations, int evaluation,
                                                                       datamunge_algorithms_BorweinTrace* out);

/** @brief Releases the steps of a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BorweinTrace_free(datamunge_algorithms_BorweinTrace* trace);

/** @brief log10 of Brent's exact-arithmetic error bound pi^2 4^(n+2) exp(-2 pi 4^n), n = max(0, iterations).
 *  @param iterations Update index.
 *  @return The decimal logarithm, or -infinity when it is below the double range. */
DATAMUNGE_C_API double datamunge_algorithms_borwein_pi_log10_error_bound(int iterations);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BORWEIN_PI_H */
