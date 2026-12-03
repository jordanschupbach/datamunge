/** @file parallel_tempering.h
 *  @brief Parallel tempering (replica-exchange Metropolis) over a C objective callback.
 *
 *  C++: datamunge/optim/parallel_tempering.hpp (class ParallelTempering) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_PARALLEL_TEMPERING_H
#define DATAMUNGE_OPTIM_PARALLEL_TEMPERING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief ParallelTempering controls (the C++ ParallelTemperingOptions, same defaults). */
typedef struct datamunge_optim_ParallelTemperingOptions {
  size_t num_replicas;        /**< Replicas, at least 2 (C++ default 10). */
  double initial_temperature; /**< Hottest temperature, above final_temperature (default 10.0). */
  double final_temperature;   /**< Positive coldest temperature (default 0.1). */
  double step_std_dev;        /**< Positive proposal scale at the coldest slot (default 1.0). */
  size_t swap_interval;       /**< Sweeps between exchange rounds, at least 1 (default 10). */
  size_t max_sweeps;          /**< Number of sweeps (default 2000). */
  uint64_t seed;              /**< MT19937-64 seed (default 42). */
} datamunge_optim_ParallelTemperingOptions;

/** @brief One attempted exchange of the states in slots `slot` and `slot + 1`. */
typedef struct datamunge_optim_SwapAttempt {
  size_t sweep;       /**< Zero-based sweep after which the exchange was attempted. */
  size_t slot;        /**< Lower slot of the pair (slot 0 is the hottest). */
  double probability; /**< Metropolis acceptance probability of the exchange. */
  int accepted;       /**< Nonzero when the states were exchanged. */
} datamunge_optim_SwapAttempt;

/** @brief Run trace (the C++ TemperingHistory); per-sweep tables are row-major
 *         `sweeps x num_replicas`. Arrays are owned by the struct and released with
 *         datamunge_optim_TemperingHistory_free(). */
typedef struct datamunge_optim_TemperingHistory {
  double* temperatures;                /**< Ladder (num_replicas entries), slot 0 hottest. */
  size_t num_replicas;                 /**< Slots per sweep row (0 until the ladder is set). */
  unsigned char* accepted;             /**< 1 when the slot's proposal was accepted. */
  double* value;                       /**< Objective of the slot's state after the sweep. */
  size_t* replica;                     /**< Identity of the walker in the slot. */
  double* best_value;                  /**< Best objective after each sweep (sweeps entries). */
  size_t sweeps;                       /**< Number of recorded sweeps. */
  datamunge_optim_SwapAttempt* swaps;  /**< Every attempted exchange, in order. */
  size_t swap_count;                   /**< Number of entries in swaps. */
} datamunge_optim_TemperingHistory;

/** @brief Releases the arrays of @p history and empties it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_optim_TemperingHistory_free(datamunge_optim_TemperingHistory* history);

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_ParallelTemperingOptions datamunge_optim_ParallelTemperingOptions_default(void);

/** @brief Runs max_sweeps sweeps of per-slot Metropolis updates on a geometric temperature
 *         ladder, with adjacent exchanges every swap_interval sweeps.
 *
 *  Proposal scale at slot i is step_std_dev * sqrt(T_i / T_min). Normals and uniforms come
 *  from datamunge_random_normal / datamunge_random_uniform01 on one MT19937-64 stream (the
 *  C++ <random> draws differ).
 *  @param options Controls.  @param function The objective (non-NULL callback).
 *  @param coordinates Start point of every replica; on success overwritten with the best
 *         state seen.  @param n Dimension.  @param value Receives the best objective value.
 *  @param history NULL, or a struct that is overwritten (previous arrays are not released)
 *         with the trace; on failure it holds what was recorded so far. Release it with
 *         datamunge_optim_TemperingHistory_free() in both cases.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ParallelTempering: num_replicas must be
 *          at least 2", "ParallelTempering: final_temperature must be positive",
 *          "ParallelTempering: initial_temperature must exceed final_temperature",
 *          "ParallelTempering: step_std_dev must be positive", "ParallelTempering:
 *          swap_interval must be at least 1"); DATAMUNGE_NO_MEMORY; or the callback's failure
 *          (coordinates are then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_ParallelTempering_optimize(
    const datamunge_optim_ParallelTemperingOptions* options,
    const datamunge_optim_ArbitraryFunction* function, double* coordinates, size_t n, double* value,
    datamunge_optim_TemperingHistory* history);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_PARALLEL_TEMPERING_H */
