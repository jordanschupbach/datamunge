/** @file equi_energy_search.h
 *  @brief Equi-energy-inspired bounded optimization: a temperature ladder of Metropolis chains
 *         with bounded per-temperature archives and jumps to archived warmer states of the same
 *         energy ring.
 *
 *  Draws come from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h): uniform01() for initial chains and acceptance tests, normal() for proposals and
 *  uniform_u64() for picking an archived state.
 *  C++: datamunge/optim/equi_energy_search.hpp (EquiEnergySearch) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_EQUI_ENERGY_SEARCH_H
#define DATAMUNGE_OPTIM_EQUI_ENERGY_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Work cap, temperature ladder and energy-history controls (C++ EquiEnergyOptions). */
typedef struct datamunge_optim_EquiEnergyOptions {
  size_t        evaluations;       /**< Positive cap including all chains. Default 1000. */
  uint64_t      seed;              /**< MT19937-64 seed. Default 42. */
  const double* temperatures;      /**< At least two strictly increasing positive temperatures (borrowed). */
  size_t        temperature_count; /**< Their number. Default 3 ({0.2, 1, 5}). */
  double        ring_width;        /**< Positive finite energy ring width. Default 1. */
  double        jump_probability;  /**< Probability of looking for a ring jump, in [0, 1]. Default 0.25. */
  double        proposal_scale;    /**< Gaussian deviation in box widths, in (0, 1]. Default 0.15. */
  size_t        history_capacity;  /**< Positive FIFO capacity per temperature. Default 128. */
} datamunge_optim_EquiEnergyOptions;

/** @brief Run statistics (C++ EquiEnergyResult without the coordinates). */
typedef struct datamunge_optim_EquiEnergyResult {
  double value;          /**< Best evaluated loss. */
  size_t evaluations;    /**< Objective calls made. */
  size_t jumps;          /**< Proposed jumps with a nonempty matching energy ring. */
  size_t accepted_jumps; /**< Accepted archived-state transitions. */
} datamunge_optim_EquiEnergyResult;

/** @brief The documented defaults (temperatures point at a static {0.2, 1, 5}). */
DATAMUNGE_C_API datamunge_optim_EquiEnergyOptions datamunge_optim_EquiEnergyOptions_default(void);

/** @brief Runs the ladder from @p start and reports the earliest best point and statistics.
 *  @param options Controls.  @param function Objective.  @param start n start coordinates.
 *  @param n Dimension.  @param lower Lower bounds.  @param lower_size Their count.
 *  @param upper Upper bounds.  @param upper_size Their count.
 *  @param coordinates Receives the n best coordinates (may alias @p start).
 *  @param result Receives the statistics.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (the boxed-search errors, "Invalid equi-energy
 *          options", "Equi-energy temperatures must be positive and strictly increasing");
 *          DATAMUNGE_DOMAIN_ERROR ("Boxed search requires finite objective values");
 *          DATAMUNGE_NO_MEMORY; or a callback's status (outputs then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_EquiEnergySearch_run(
    const datamunge_optim_EquiEnergyOptions* options, const datamunge_optim_ArbitraryFunction* function,
    const double* start, size_t n, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    double* coordinates, datamunge_optim_EquiEnergyResult* result);

/** @brief datamunge_optim_EquiEnergySearch_run() from and into @p coordinates; @p value receives
 *         the best loss. */
DATAMUNGE_C_API datamunge_status datamunge_optim_EquiEnergySearch_optimize(
    const datamunge_optim_EquiEnergyOptions* options, const datamunge_optim_ArbitraryFunction* function,
    double* coordinates, size_t n, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_EQUI_ENERGY_SEARCH_H */
