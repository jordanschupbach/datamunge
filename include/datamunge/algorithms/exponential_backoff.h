/** @file exponential_backoff.h
 *  @brief Checked finite capped backoff windows, explicit/seeded jitter and cumulative idle waits.
 *
 *  Attempt k is the zero-based wait before retry k+1. The window is min(base*2^k, cap) for
 *  finite nonnegative base and cap, computed by an exponent/mantissa comparison before ldexp
 *  (no intermediate infinity). A delay is u*window for a unit variate u in [0,1].
 *
 *  C++: datamunge/algorithms/exponential_backoff.hpp wraps this API.
 *
 *  Reference: Marc Brooker (2015), Exponential Backoff And Jitter, AWS Architecture Blog.
 */
#ifndef DATAMUNGE_ALGORITHMS_EXPONENTIAL_BACKOFF_H
#define DATAMUNGE_ALGORITHMS_EXPONENTIAL_BACKOFF_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Default seed of the original xorshift64 jitter stream. */
#define DATAMUNGE_ALGORITHMS_BACKOFF_DEFAULT_SEED 88172645463325252ULL

/** @brief One checked retry window, applied unit variate and finite delay. */
typedef struct datamunge_algorithms_BackoffStep {
  int attempt;  /**< Zero-based retry-wait index. */
  double window; /**< Checked capped maximum wait. */
  double u;     /**< Applied unit variate (one is a full window). */
  double delay; /**< u*window. */
  bool capped;  /**< True when the cap branch was taken. */
  bool scaled;  /**< True when ldexp was used for positive k. */
} datamunge_algorithms_BackoffStep;

/** @brief Owned steps and cumulative idle waits. Release with datamunge_algorithms_BackoffSchedule_free(). */
typedef struct datamunge_algorithms_BackoffSchedule {
  datamunge_algorithms_BackoffStep* steps; /**< count records (library-allocated). */
  double* retry_times;                     /**< count cumulative idle waits (library-allocated). */
  size_t count;                            /**< Number of steps. */
  double total_delay;                      /**< Final cumulative wait, zero when empty. */
  bool jittered;                           /**< True for explicit nonempty uniforms or a seeded schedule. */
} datamunge_algorithms_BackoffSchedule;

/** @brief Releases the arrays of @p schedule and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_BackoffSchedule_free(datamunge_algorithms_BackoffSchedule* schedule);

/** @brief One capped window with explicit variate @p u.
 *  @return DATAMUNGE_INVALID_ARGUMENT on negative k, nonfinite/negative base or cap, or u outside [0,1]. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_exponential_backoff_step(int k, double base, double cap, double u,
                                                                               datamunge_algorithms_BackoffStep* out);

/** @brief Windows for attempts 0..n-1 in a library-allocated array (*out NULL when n = 0).
 *  @return DATAMUNGE_INVALID_ARGUMENT on negative n or bad base/cap; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_exponential_backoff_windows(int n, double base, double cap,
                                                                                  double** out, size_t* count);

/** @brief Schedule of n steps with explicit uniforms (uniform_count 0 selects full windows).
 *  @return DATAMUNGE_INVALID_ARGUMENT on bad n/base/cap, uniform_count not 0 or n, or a uniform outside
 *          [0,1]; DATAMUNGE_OVERFLOW when the cumulative wait exceeds DBL_MAX; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_exponential_backoff_schedule(
    int n, double base, double cap, const double* uniforms, size_t uniform_count,
    datamunge_algorithms_BackoffSchedule* out);

/** @brief Schedule of n steps jittered by the xorshift64 stream (x^=x<<13, x^=x>>7, x^=x<<17, u=(x>>11)*2^-53).
 *  @return DATAMUNGE_INVALID_ARGUMENT on bad n/base/cap or a zero seed; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_exponential_backoff_seeded(
    int n, double base, double cap, uint64_t seed, datamunge_algorithms_BackoffSchedule* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_EXPONENTIAL_BACKOFF_H */
