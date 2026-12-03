/** @file guided_local_search.h
 *  @brief Budgeted guided local search with feature penalties over type-erased states.
 *
 *  States and moves follow the neighborhood-search interface of neighborhood_search.h: each
 *  scan of the current state opens a datamunge_optim_NeighborhoodScan with index 0 and takes
 *  the first move whose augmented loss f + strength * (sum of active penalties) improves on the
 *  current one. The random stream is the caller's datamunge_random_Source, or MT19937-64 seeded
 *  with the options' seed when NULL; it is only handed to the scan.
 *
 *  C++: datamunge/optim/guided_local_search.hpp (guided_local_search) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_GUIDED_LOCAL_SEARCH_H
#define DATAMUNGE_OPTIM_GUIDED_LOCAL_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/neighborhood_search.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Objective-call budget, seed and feature penalty strength (C++ GuidedLocalOptions). */
typedef struct datamunge_optim_GuidedLocalOptions {
  size_t evaluations;      /**< Positive call cap, including the start. Default 1000. */
  uint64_t seed;           /**< Seed of the default stream. Default 42. */
  double penalty_strength; /**< Finite positive multiplier of the sum of active penalties. Default 1. */
} datamunge_optim_GuidedLocalOptions;

/** @brief The active features of a state. */
typedef struct datamunge_optim_GuidedLocalFeatures {
  /** @brief Writes the zero-based indices of the features active in @p state as an array allocated with
   *         datamunge_alloc() (the search releases it with datamunge_free(); NULL is allowed when
   *         *count is 0). On failure nothing is written that the search must release. */
  datamunge_status (*features)(void* user, const void* state, size_t** indices, size_t* count);
  void* user; /**< Passed to features. */
} datamunge_optim_GuidedLocalFeatures;

/** @brief The documented defaults {1000, 42, 1}. */
DATAMUNGE_C_API datamunge_optim_GuidedLocalOptions datamunge_optim_GuidedLocalOptions_default(void);

/** @brief Escapes discrete local optima with penalties on costly active features.
 *
 *  Each scan takes the first move whose augmented loss (long double) is strictly below the current
 *  one. After a scan that scored moves without improvement, the penalty of every active feature tied
 *  for the largest utility cost / (1 + penalty) is incremented and the same neighborhood is scanned
 *  again. An empty scan or no positive utility ends the search with NO_MOVE. Every objective call
 *  counts against the cap; the incumbent minimizes the original loss.
 *  @param state_type State type.  @param initial Borrowed starting state.  @param objective Loss.
 *  @param costs Feature costs (finite, nonnegative).  @param n_costs Number of features (positive).
 *  @param features Active features of a state (called before the state is scored).
 *  @param scan Ordered moves of a state (index 0).  @param options Controls.
 *  @param rng Random source, or NULL for MT19937-64(options->seed).
 *  @param out Receives the result.  @param penalties Caller buffer of @p n_costs final penalties.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid guided local search controls or feature
 *          costs", "Active features must contain unique valid indices"); DATAMUNGE_DOMAIN_ERROR
 *          ("Neighborhood loss must be finite"); a callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_guided_local_search(
    const datamunge_optim_ObjectType* state_type, const void* initial,
    const datamunge_optim_NeighborhoodObjective* objective, const double* costs, size_t n_costs,
    const datamunge_optim_GuidedLocalFeatures* features, const datamunge_optim_NeighborhoodScan* scan,
    const datamunge_optim_GuidedLocalOptions* options, datamunge_random_Source* rng,
    datamunge_optim_NeighborhoodResult* out, size_t* penalties);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_GUIDED_LOCAL_SEARCH_H */
