/** @file scatter_search.h
 *  @brief Scatter search over type-erased states: stochastic diversification, a quality and diversity
 *         reference set, and forward path relinking between reference pairs under one budget.
 *
 *  States and moves follow the neighborhood-search interface of neighborhood_search.h; path relinking
 *  uses datamunge_optim_relink() (path_relink.h). Distances are reported through a
 *  datamunge_optim_PathRelinkDistance whose magnitude is also the reference-set separation: for this
 *  search the magnitude must be the distance converted to uint64_t (two's complement for a negative
 *  signed distance, which the C++ code converted to std::size_t), and the negative flag marks negative
 *  distances for relinking. The random stream is the caller's datamunge_random_Source, or MT19937-64
 *  seeded with the options' seed when NULL; it is only handed to the callbacks.
 *
 *  C++: datamunge/optim/scatter_search.hpp (scatter_search) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_SCATTER_SEARCH_H
#define DATAMUNGE_OPTIM_SCATTER_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/neighborhood_search.h>
#include <datamunge/optim/path_relink.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Reference-set sizes and work controls (C++ ScatterSearchOptions). */
typedef struct datamunge_optim_ScatterSearchOptions {
  size_t evaluations;           /**< Positive cap counting diversification and relinking. Default 1000. */
  uint64_t seed;                /**< Seed of the default stream. Default 42. */
  size_t reference_size;        /**< Positive total capacity of the reference set. Default 8. */
  size_t quality_size;          /**< Slots selected by loss, in [1, reference_size]. Default 4. */
  size_t diversification_batch; /**< Positive random candidates generated per reference update. Default 12. */
} datamunge_optim_ScatterSearchOptions;

/** @brief Stochastic generator of new feasible states. */
typedef struct datamunge_optim_ScatterDiversify {
  /** @brief Constructs a new state into raw storage @p state and sets *has_state to 1, or sets
   *         *has_state to 0 and constructs nothing (ends the current batch). */
  datamunge_status (*diversify)(void* user, datamunge_random_Source* rng, void* state, int* has_state);
  void* user; /**< Passed to diversify. */
} datamunge_optim_ScatterDiversify;

/** @brief The documented defaults {1000, 42, 8, 4, 12}. */
DATAMUNGE_C_API datamunge_optim_ScatterSearchOptions datamunge_optim_ScatterSearchOptions_default(void);

/** @brief Combines quality and diversity references with forward relinking.
 *
 *  Each round scores up to diversification_batch new states, then refreshes the reference set from the
 *  pool (stably sorted by loss): quality slots take the lowest losses, the remaining slots maximize the
 *  minimum separation to the references already chosen, and states at separation zero are skipped.
 *  Every pair (i, j > i) of references is then relinked from the worse member toward the better one
 *  (toward i on ties); the best state scored on each path joins the next pool. A round that scores
 *  nothing stops the search with NO_MOVE. The accepted count records path steps.
 *  @param state_type State type.  @param initial Borrowed starting state.  @param objective Loss.
 *  @param diversify Generator.  @param distance Metric (see the file comment for its magnitude).
 *  @param forward Moves of the path endpoint toward the guide (index 0).
 *  @param set_guide Called with forward->user before each relink with the guide (borrowed until the relink
 *         returns) that the forward scan must move toward; may be NULL.
 *  @param options Controls.  @param rng Random source, or NULL for MT19937-64(options->seed).
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid scatter search budget or reference-set
 *          controls"); DATAMUNGE_DOMAIN_ERROR ("Neighborhood loss must be finite"); a callback's status;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_scatter_search(
    const datamunge_optim_ObjectType* state_type, const void* initial,
    const datamunge_optim_NeighborhoodObjective* objective, const datamunge_optim_ScatterDiversify* diversify,
    const datamunge_optim_PathRelinkDistance* distance, const datamunge_optim_NeighborhoodScan* forward,
    void (*set_guide)(void* user, const void* guide), const datamunge_optim_ScatterSearchOptions* options,
    datamunge_random_Source* rng, datamunge_optim_NeighborhoodResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_SCATTER_SEARCH_H */
