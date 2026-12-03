/** @file variable_neighborhood_search.h
 *  @brief Budgeted variable-neighborhood descent, basic and reduced VNS, and iterated local search
 *         over type-erased states.
 *
 *  States and moves follow the neighborhood-search interface of neighborhood_search.h: local
 *  descent scans the moves of an indexed neighborhood (datamunge_optim_NeighborhoodScan opened
 *  with the neighborhood index), shakes are proposals with the neighborhood index and
 *  perturbations are proposals with index 0. The random stream is the caller's
 *  datamunge_random_Source, or MT19937-64 seeded with the options' seed when NULL; a shuffled
 *  descent order is a Fisher-Yates pass over datamunge_random_uniform_u64() (the C++ code used
 *  std::shuffle before the C port).
 *
 *  C++: datamunge/optim/variable_neighborhood_search.hpp (variable_neighborhood_search,
 *  iterated_local_search) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_VARIABLE_NEIGHBORHOOD_SEARCH_H
#define DATAMUNGE_OPTIM_VARIABLE_NEIGHBORHOOD_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/neighborhood_search.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Descent, local search after shaking, or shaking alone (C++ VariableNeighborhoodMethod). */
typedef enum datamunge_optim_VariableNeighborhoodMethod {
  DATAMUNGE_OPTIM_VNS_DESCENT = 0, /**< First-improvement scans across the neighborhoods. */
  DATAMUNGE_OPTIM_VNS_BASIC = 1,   /**< Shake, then descend. */
  DATAMUNGE_OPTIM_VNS_REDUCED = 2  /**< Score the shake directly. */
} datamunge_optim_VariableNeighborhoodMethod;

/** @brief Budget, seed and neighborhood order (C++ VariableNeighborhoodOptions). */
typedef struct datamunge_optim_VariableNeighborhoodOptions {
  size_t evaluations;  /**< Positive objective-call cap, including initialization. Default 1000. */
  uint64_t seed;       /**< Seed of the default stream. Default 42. */
  size_t neighborhoods; /**< Positive number of indexed neighborhoods. Default 1. */
  int shuffle_order;   /**< Nonzero: shuffle the descent order once per descent. Default 0. */
} datamunge_optim_VariableNeighborhoodOptions;

/** @brief The documented defaults {1000, 42, 1, 0}. */
DATAMUNGE_C_API datamunge_optim_VariableNeighborhoodOptions datamunge_optim_VariableNeighborhoodOptions_default(void);

/** @brief Variable-neighborhood descent, basic VNS or reduced VNS. Descent restarts at the first
 *         neighborhood after a first improvement and stops when no neighborhood improves. The shaking
 *         modes cycle the shake index, return to the first neighborhood on strict improvement, and stop
 *         after a full pass without a shake. Every score call counts against one cap; the accepted
 *         count includes descent steps and accepted outer moves.
 *  @param state_type State type.  @param initial Borrowed starting state.  @param objective Loss.
 *  @param scan Local moves of a neighborhood index (unused by reduced VNS).
 *  @param shake Shaking moves of a neighborhood index (unused by descent; may then be NULL).
 *  @param method The mode.  @param options Controls.
 *  @param rng Random source, or NULL for MT19937-64(options->seed).  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid variable-neighborhood search controls");
 *          DATAMUNGE_DOMAIN_ERROR ("Neighborhood loss must be finite"); a callback's status;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_variable_neighborhood_search(
    const datamunge_optim_ObjectType* state_type, const void* initial,
    const datamunge_optim_NeighborhoodObjective* objective, const datamunge_optim_NeighborhoodScan* scan,
    const datamunge_optim_NeighborhoodProposal* shake, datamunge_optim_VariableNeighborhoodMethod method,
    const datamunge_optim_VariableNeighborhoodOptions* options, datamunge_random_Source* rng,
    datamunge_optim_NeighborhoodResult* out);

/** @brief Iterated local search: descends from the start, then perturbs the current local optimum
 *         (proposal index 0) and descends again, accepting strictly better local optima. An empty
 *         perturbation ends the search with NO_MOVE.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Local search budget and neighborhood count must be
 *          positive"); DATAMUNGE_DOMAIN_ERROR ("Neighborhood loss must be finite"); a callback's
 *          status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_iterated_local_search(
    const datamunge_optim_ObjectType* state_type, const void* initial,
    const datamunge_optim_NeighborhoodObjective* objective, const datamunge_optim_NeighborhoodScan* scan,
    const datamunge_optim_NeighborhoodProposal* perturb, const datamunge_optim_VariableNeighborhoodOptions* options,
    datamunge_random_Source* rng, datamunge_optim_NeighborhoodResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_VARIABLE_NEIGHBORHOOD_SEARCH_H */
