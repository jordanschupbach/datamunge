/** @file harmony_search.h
 *  @brief Harmony search (memory consideration, pitch adjustment, random selection) over a C objective callback.
 *
 *  C++: datamunge/optim/harmony_search.hpp (class HarmonySearch) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_HARMONY_SEARCH_H
#define DATAMUNGE_OPTIM_HARMONY_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief HarmonySearch controls (the C++ HarmonySearchOptions, same defaults). */
typedef struct datamunge_optim_HarmonySearchOptions {
  size_t population_size;            /**< Harmony memory size, at least 2 (C++ default 30). */
  double memory_consideration_rate;  /**< Probability in (0, 1) of drawing from memory (default 0.9). */
  double pitch_adjustment_rate;      /**< Probability in [0, 1] of a pitch adjustment (default 0.3). */
  double bandwidth_fraction;         /**< Positive pitch bandwidth as a fraction of the box width (default 0.05). */
  size_t max_iterations;             /**< Maximum improvisations (default 5000). */
  double tolerance;                  /**< Best-value change counted as stagnation (default 1e-10). */
  uint64_t seed;                     /**< MT19937-64 seed (default 42). */
} datamunge_optim_HarmonySearchOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_HarmonySearchOptions datamunge_optim_HarmonySearchOptions_default(void);

/** @brief Minimizes @p function over the box [lower_bound, upper_bound].
 *
 *  Draws come from datamunge_random_uniform01 / datamunge_random_uniform /
 *  datamunge_random_uniform_u64 on a MT19937-64 stream (the C++ <random> distribution draws
 *  differ). Stops after more than 20 * population_size consecutive stagnant improvisations.
 *  @param options Controls.  @param function The objective (non-NULL callback).
 *  @param coordinates Initial guess (clamped into the box and used as member 0); on success
 *         overwritten with the best point found.  @param n Dimension.
 *  @param lower_bound Lower box ends.  @param lower_size Their count (must be @p n).
 *  @param upper_bound Upper box ends.  @param upper_size Their count (must be @p n).
 *  @param value Receives the best objective value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("HarmonySearch::optimize: coordinates must not be empty",
 *          "HarmonySearch::optimize: bound size must match coordinates size",
 *          "HarmonySearch::optimize: lower_bound must be < upper_bound in every dimension",
 *          "HarmonySearch::optimize: population_size must be at least 2",
 *          "HarmonySearch::optimize: memory_consideration_rate must be in (0, 1)",
 *          "HarmonySearch::optimize: pitch_adjustment_rate must be in [0, 1]",
 *          "HarmonySearch::optimize: bandwidth_fraction must be positive");
 *          DATAMUNGE_NO_MEMORY; or the callback's failure (coordinates are then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_HarmonySearch_optimize(const datamunge_optim_HarmonySearchOptions* options,
    const datamunge_optim_ArbitraryFunction* function, double* coordinates, size_t n, const double* lower_bound,
    size_t lower_size, const double* upper_bound, size_t upper_size, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_HARMONY_SEARCH_H */
