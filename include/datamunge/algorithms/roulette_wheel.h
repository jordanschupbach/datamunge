/** @file roulette_wheel.h
 *  @brief Fitness-proportionate (roulette-wheel) selection over a strict-upper cumulative table.
 *
 *  Draws come from the 13/7/17 xorshift stream of selection_rng.h (top 53 bits); each draw
 *  binary-searches the first cumulative bucket strictly above uniform * total.
 *
 *  C++: datamunge/algorithms/roulette_wheel.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_ROULETTE_WHEEL_H
#define DATAMUNGE_ALGORITHMS_ROULETTE_WHEEL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Population, draw and history caps; zero disables a cap. */
typedef struct datamunge_algorithms_RouletteOptions {
  size_t max_population;    /**< Fitness entry count (default 1000000). */
  size_t max_draws;         /**< Requested sample count (default 1000000). */
  size_t max_trace_entries; /**< Retained draw records (default 1000000). */
} datamunge_algorithms_RouletteOptions;

/** @brief One draw: raw word, uniform, target, bucket and its bounds. */
typedef struct datamunge_algorithms_RouletteDraw {
  uint64_t raw;       /**< xorshift output. */
  double uniform;     /**< Top-53-bit uniform in [0,1). */
  double target;      /**< uniform * total, clamped below the total. */
  size_t index;       /**< Selected bucket. */
  double lower;       /**< Cumulative mass preceding the bucket. */
  double upper;       /**< Cumulative mass ending the bucket. */
  size_t comparisons; /**< Binary-search comparisons of this draw. */
} datamunge_algorithms_RouletteDraw;

/** @brief Picks, counts and model of one run. Release with datamunge_algorithms_RouletteRun_free(). */
typedef struct datamunge_algorithms_RouletteRun {
  size_t* picks;                           /**< Sampled ids. */
  size_t picks_size;                       /**< Number of picks (n). */
  size_t* counts;                          /**< Per-id totals (population entries). */
  double* cumulative;                      /**< Cumulative weights (population entries). */
  size_t population;                       /**< Number of fitness entries. */
  double total;                            /**< Positive CDF total. */
  bool scaled;                             /**< Whether max-weight scaling was required. */
  size_t comparisons;                      /**< Comparisons across all draws. */
  datamunge_algorithms_RouletteDraw* draws; /**< Draw records (trace only), else NULL. */
  size_t draws_size;                       /**< Number of draw records. */
} datamunge_algorithms_RouletteRun;

/** @brief Default options (every cap 1000000).
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_RouletteOptions datamunge_algorithms_RouletteOptions_default(void) {
  datamunge_algorithms_RouletteOptions o;
  o.max_population = 1000000;
  o.max_draws = 1000000;
  o.max_trace_entries = 1000000;
  return o;
}

/** @brief Draws n ids proportionally to fitness.
 *  @param fitness Finite nonnegative weights, not all zero.
 *  @param size Number of weights (positive).
 *  @param n Draw count.
 *  @param seed xorshift seed (zero uses the fixed fallback).
 *  @param options Caps.
 *  @param capture Nonzero to record every draw.
 *  @param out Receives the run; release with datamunge_algorithms_RouletteRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("roulette: empty model", "roulette: invalid
 *          fitness", "roulette: zero model"); DATAMUNGE_LENGTH_ERROR for a cap; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_roulette_wheel_run(const double* fitness, size_t size, size_t n,
                                                                         uint64_t seed,
                                                                         datamunge_algorithms_RouletteOptions options,
                                                                         int capture, datamunge_algorithms_RouletteRun* out);

/** @brief Releases a run's arrays (NULL is accepted).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_RouletteRun_free(datamunge_algorithms_RouletteRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ROULETTE_WHEEL_H */
