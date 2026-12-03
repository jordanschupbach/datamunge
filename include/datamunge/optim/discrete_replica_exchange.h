/** @file discrete_replica_exchange.h
 *  @brief Parallel tempering over type-erased discrete states: Metropolis moves at a fixed
 *         temperature ladder and swaps of adjacent replicas.
 *
 *  States and moves follow the neighborhood-search interface of neighborhood_search.h. The
 *  random stream is the caller's datamunge_random_Source, or MT19937-64 seeded with the
 *  options' seed when NULL; Metropolis and swap tests compare datamunge_random_uniform01()
 *  with the acceptance ratio (the C++ code used std::uniform_real_distribution before the C port).
 *
 *  C++: datamunge/optim/discrete_replica_exchange.hpp (discrete_replica_exchange) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_DISCRETE_REPLICA_EXCHANGE_H
#define DATAMUNGE_OPTIM_DISCRETE_REPLICA_EXCHANGE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/neighborhood_search.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Evaluation cap, seed and ladder (C++ DiscreteReplicaOptions). */
typedef struct datamunge_optim_DiscreteReplicaOptions {
  size_t evaluations;          /**< Positive global cap, including initialization. Default 1000. */
  uint64_t seed;               /**< Seed of the default stream. Default 42. */
  const double* temperatures;  /**< Borrowed positive, finite, strictly increasing ladder. */
  size_t temperature_count;    /**< Ladder length. Default 3 ({0.25, 1, 4}). */
} datamunge_optim_DiscreteReplicaOptions;

/** @brief Incumbent and exchange counts (C++ DiscreteReplicaResult); release with
 *         datamunge_optim_NeighborhoodResult_free(&result.search). */
typedef struct datamunge_optim_DiscreteReplicaResult {
  datamunge_optim_NeighborhoodResult search; /**< Best trial, call and local-move counts. */
  size_t exchanges;                          /**< Attempted swaps. */
  size_t accepted_exchanges;                 /**< Accepted swaps. */
} datamunge_optim_DiscreteReplicaResult;

/** @brief The documented defaults {1000, 42, {0.25, 1, 4}, 3} (the ladder is static storage). */
DATAMUNGE_C_API datamunge_optim_DiscreteReplicaOptions datamunge_optim_DiscreteReplicaOptions_default(void);

/** @brief Replica exchange: scores min(count, evaluations) borrowed initial states (cold end first),
 *         then sweeps one proposal per replica with Metropolis acceptance at its temperature and,
 *         after each completed sweep, tries swaps of adjacent pairs (alternating the pair partition
 *         for ladders longer than two). A sweep without proposals ends the search with NO_MOVE.
 *  @param state_type State type.  @param initial @p count borrowed states, in ladder order.
 *  @param count Number of states.  @param objective Loss.  @param proposal Moves (index 0).
 *  @param options Controls.  @param rng Random source, or NULL for MT19937-64(options->seed).
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Replica exchange requires a matching ladder and
 *          positive budget", "Replica temperatures must be positive and strictly increasing");
 *          DATAMUNGE_DOMAIN_ERROR ("Replica loss must be finite"); a callback's status;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_discrete_replica_exchange(
    const datamunge_optim_ObjectType* state_type, const void* const* initial, size_t count,
    const datamunge_optim_NeighborhoodObjective* objective, const datamunge_optim_NeighborhoodProposal* proposal,
    const datamunge_optim_DiscreteReplicaOptions* options, datamunge_random_Source* rng,
    datamunge_optim_DiscreteReplicaResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_DISCRETE_REPLICA_EXCHANGE_H */
