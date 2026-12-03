/** @file simulated_annealing.h
 *  @brief Gaussian-proposal simulated annealing over a C objective callback.
 *
 *  C++: datamunge/optim/simulated_annealing.hpp (class SimulatedAnnealing) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_SIMULATED_ANNEALING_H
#define DATAMUNGE_OPTIM_SIMULATED_ANNEALING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief SimulatedAnnealing controls (the C++ SimulatedAnnealingOptions, same defaults). */
typedef struct datamunge_optim_SimulatedAnnealingOptions {
  double initial_temperature; /**< Starting Metropolis temperature (C++ default 10.0). */
  double cooling_rate;        /**< Geometric temperature multiplier (default 0.98). */
  size_t max_iterations;      /**< Number of proposals (default 10000). */
  double step_std_dev;        /**< Gaussian proposal standard deviation (default 1.0). */
  uint64_t seed;              /**< MT19937-64 seed (default 42). */
} datamunge_optim_SimulatedAnnealingOptions;

/** @brief Per-proposal trace (the C++ AnnealingHistory); arrays of `size` entries owned by the
 *         struct and released with datamunge_optim_AnnealingHistory_free(). */
typedef struct datamunge_optim_AnnealingHistory {
  double* temperature;     /**< Temperature used for each proposal. */
  double* proposal_value;  /**< Objective at each proposal. */
  double* current_value;   /**< Objective of the current state after each iteration. */
  double* best_value;      /**< Best objective seen after each iteration. */
  unsigned char* accepted; /**< 1 when the proposal was accepted. */
  size_t size;             /**< Number of recorded iterations. */
} datamunge_optim_AnnealingHistory;

/** @brief Releases the arrays of @p history and empties it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_optim_AnnealingHistory_free(datamunge_optim_AnnealingHistory* history);

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_SimulatedAnnealingOptions datamunge_optim_SimulatedAnnealingOptions_default(void);

/** @brief Runs max_iterations Metropolis proposals from @p coordinates.
 *
 *  Each proposal adds step_std_dev * N(0, 1) to every coordinate; uphill moves are accepted
 *  when uniform01 < exp(-delta / max(T, 1e-12)); T is multiplied by cooling_rate after each
 *  proposal. Normals and uniforms come from datamunge_random_normal / datamunge_random_uniform01
 *  on one MT19937-64 stream (the C++ <random> draws differ).
 *  @param options Controls.  @param function The objective (non-NULL callback).
 *  @param coordinates Start point; on success overwritten with the best state seen.
 *  @param n Dimension.  @param value Receives the best objective value.
 *  @param history NULL, or a struct that is overwritten (previous arrays are not released)
 *         with the trace; on failure it holds the completed iterations. Release it with
 *         datamunge_optim_AnnealingHistory_free() in both cases.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY; or the callback's failure (coordinates are then
 *          unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_SimulatedAnnealing_optimize(
    const datamunge_optim_SimulatedAnnealingOptions* options,
    const datamunge_optim_ArbitraryFunction* function, double* coordinates, size_t n, double* value,
    datamunge_optim_AnnealingHistory* history);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_SIMULATED_ANNEALING_H */
