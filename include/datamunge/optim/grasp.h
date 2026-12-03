/** @file grasp.h
 *  @brief Greedy randomized adaptive search (GRASP): restricted-candidate-list selection and budgeted
 *         multistart descent, optionally followed by path relinking, over type-erased states.
 *
 *  States and moves follow the neighborhood-search interface of neighborhood_search.h: local descent
 *  scans the moves of an indexed neighborhood (datamunge_optim_NeighborhoodScan opened with the
 *  neighborhood index), constructions write a new state into storage owned by the search, and path
 *  relinking uses datamunge_optim_relink() (path_relink.h). The random stream is the caller's
 *  datamunge_random_Source, or MT19937-64 seeded with the options' seed when NULL; callbacks receive
 *  the same source. Draws that the C++ code took from <random> before the C port are now:
 *  - the restricted-candidate pick: datamunge_random_uniform_u64() (was std::uniform_int_distribution);
 *  - a shuffled descent order: a Fisher-Yates pass over datamunge_random_uniform_u64() (was std::shuffle);
 *  - the alpha choice: a cumulative-weight roulette over datamunge_random_uniform01() (was
 *    std::discrete_distribution); a single alpha is chosen without a draw.
 *
 *  C++: datamunge/optim/grasp.hpp (grasp_choose, grasp_search, grasp_path_relink) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_GRASP_H
#define DATAMUNGE_OPTIM_GRASP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/neighborhood_search.h>
#include <datamunge/optim/path_relink.h>
#include <datamunge/optim/variable_neighborhood_search.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Budget, construction randomness and adaptive alpha controls (C++ GraspOptions). */
typedef struct datamunge_optim_GraspOptions {
  datamunge_optim_VariableNeighborhoodOptions local; /**< Global budget, seed and descent order. */
  const double* alphas;      /**< Borrowed construction controls in [0, 1]; at least one. Default {0.3}. */
  size_t alpha_count;        /**< Number of alphas. */
  size_t adaptation_interval; /**< Completed starts between probability updates; zero disables. Default 8. */
} datamunge_optim_GraspOptions;

/** @brief Owned GRASP result (C++ GraspResult); release with datamunge_optim_GraspResult_free(). */
typedef struct datamunge_optim_GraspResult {
  datamunge_optim_NeighborhoodResult search; /**< Best scored state and work counts. */
  double* alpha_probabilities; /**< Normalized final selection probabilities, one per alpha (library-allocated). */
  size_t alpha_count;          /**< Number of probabilities. */
  size_t constructions;        /**< Successful constructions scored. */
} datamunge_optim_GraspResult;

/** @brief Randomized greedy constructor of complete feasible states. */
typedef struct datamunge_optim_GraspConstruct {
  /** @brief Constructs a state for construction control @p alpha into raw storage @p state and sets
   *         *has_state to 1, or sets *has_state to 0 and constructs nothing (ends the search). */
  datamunge_status (*construct)(void* user, double alpha, datamunge_random_Source* rng, void* state, int* has_state);
  void* user; /**< Passed to construct. */
} datamunge_optim_GraspConstruct;

/** @brief Path relinking after each descent (C++ grasp_path_relink). */
typedef struct datamunge_optim_GraspRelink {
  datamunge_optim_PathRelinkDistance distance; /**< Integral distance; zero identifies the guide. */
  datamunge_optim_NeighborhoodScan forward;    /**< Moves of the path endpoint toward the guide (index 0). */
  /** @brief Called with forward.user before each relink: the guide (borrowed until the relink returns)
   *         that the forward scan must move toward. */
  void (*set_guide)(void* user, const void* guide);
} datamunge_optim_GraspRelink;

/** @brief The documented defaults: local {1000, 42, 1, 0}, alphas {0.3}, adaptation interval 8. The
 *         default alphas point to static storage. */
DATAMUNGE_C_API datamunge_optim_GraspOptions datamunge_optim_GraspOptions_default(void);

/** @brief Destroys the best state and releases the probabilities of @p result, zeroing it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_optim_GraspResult_free(datamunge_optim_GraspResult* result);

/** @brief Selects uniformly from the threshold-based restricted candidate list: candidate i is eligible
 *         when costs[i] <= lerp(min cost, max cost, alpha) (std::lerp semantics); the pick is
 *         datamunge_random_uniform_u64() over the eligible ones in order.
 *  @param costs Heuristic costs (finite, either sign).  @param count Number of candidates.
 *  @param alpha Greediness in [0, 1]; zero restricts the choice to tied best candidates.
 *  @param rng Random source.  @param index Receives the chosen candidate index.
 *  @param has_index Receives 0 for an empty list (no draw), else 1.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("GRASP alpha must be in [0, 1]", checked first;
 *          "GRASP heuristic must be finite"); the source's status. */
DATAMUNGE_C_API datamunge_status datamunge_optim_grasp_choose(const double* costs, size_t count, double alpha,
                                                              datamunge_random_Source* rng, size_t* index,
                                                              int* has_index);

/** @brief Runs GRASP with optional reactive construction probabilities and optional path relinking.
 *
 *  The initial state is scored and descended (first-improvement scans restarting at the first
 *  neighborhood after an improvement, in a fresh optionally shuffled order). While budget remains,
 *  an alpha is drawn, a state is constructed, scored and descended; with @p relink, the descended
 *  state is then relinked toward a copy of the incumbent taken before the construction was scored
 *  (when budget remains). With several alphas and a positive adaptation interval, every
 *  interval-th completed start reweights the used alphas by 1 / (1 + relative mean loss)^4. An empty
 *  construction stops the search with NO_MOVE.
 *  @param state_type State type.  @param initial Borrowed starting state.  @param objective Loss.
 *  @param construct Constructor.  @param scan Local moves of a neighborhood index.
 *  @param relink Path relinking, or NULL for plain GRASP.  @param options Controls.
 *  @param rng Random source, or NULL for MT19937-64(options->local.seed).  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid GRASP evaluation cap or construction
 *          controls"); DATAMUNGE_DOMAIN_ERROR ("Neighborhood loss must be finite"); a callback's status;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_grasp_search(
    const datamunge_optim_ObjectType* state_type, const void* initial,
    const datamunge_optim_NeighborhoodObjective* objective, const datamunge_optim_GraspConstruct* construct,
    const datamunge_optim_NeighborhoodScan* scan, const datamunge_optim_GraspRelink* relink,
    const datamunge_optim_GraspOptions* options, datamunge_random_Source* rng, datamunge_optim_GraspResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_GRASP_H */
