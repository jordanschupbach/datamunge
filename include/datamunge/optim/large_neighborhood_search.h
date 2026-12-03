/** @file large_neighborhood_search.h
 *  @brief Randomized destroy-and-repair search over type-erased states, with optional adaptive
 *         operator weights (LNS / ALNS).
 *
 *  States follow the object interface of neighborhood_search.h; partial solutions are objects of
 *  their own type, constructed by the destroy callback into storage owned by the search. The
 *  random stream is the caller's datamunge_random_Source, or MT19937-64 seeded with the options'
 *  seed when NULL. Operators are chosen by a cumulative-weight roulette over one
 *  datamunge_random_uniform01() draw each, and annealing compares uniform01() with the
 *  Metropolis ratio (the C++ code used std::discrete_distribution and
 *  std::uniform_real_distribution before the C port).
 *
 *  C++: datamunge/optim/large_neighborhood_search.hpp (large_neighborhood_search) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_LARGE_NEIGHBORHOOD_SEARCH_H
#define DATAMUNGE_OPTIM_LARGE_NEIGHBORHOOD_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/neighborhood_search.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Controls (C++ LargeNeighborhoodOptions). */
typedef struct datamunge_optim_LargeNeighborhoodOptions {
  size_t evaluations;         /**< Positive score-call cap including the start. Default 1000. */
  uint64_t seed;              /**< Seed of the default stream. Default 42. */
  size_t destroy_operators;   /**< Positive number of destroy policies. Default 1. */
  size_t repair_operators;    /**< Positive number of repair policies. Default 1. */
  double temperature;         /**< Nonnegative finite acceptance temperature; zero is greedy. Default 0. */
  double cooling;             /**< Temperature multiplier per attempt, in (0, 1]. Default 1. */
  double reaction;            /**< Reward smoothing weight in [0, 1]; zero gives LNS. Default 0. */
  size_t reaction_interval;   /**< Positive adaptation period in attempts. Default 32. */
  size_t empty_attempt_limit; /**< Positive streak of empty constructions that ends the search. Default 32. */
} datamunge_optim_LargeNeighborhoodOptions;

/** @brief Destroy and repair operators. */
typedef struct datamunge_optim_LargeNeighborhoodOperators {
  datamunge_optim_ObjectType partial; /**< Partial-solution type; the search owns the storage. */
  /** @brief Constructs a partial solution of @p state with operator @p index into raw storage @p partial
   *         and sets *has to 1, or sets *has to 0 and constructs nothing. */
  datamunge_status (*destroy)(void* user, const void* state, size_t index, datamunge_random_Source* rng,
                              void* partial, int* has);
  /** @brief Repairs @p partial (which it may consume; the search destroys it afterwards) with operator
   *         @p index, constructing a complete state in raw storage @p state and setting *has to 1, or
   *         setting *has to 0 and constructing nothing. */
  datamunge_status (*repair)(void* user, void* partial, size_t index, datamunge_random_Source* rng, void* state,
                             int* has);
  void* user; /**< Passed to the callbacks. */
} datamunge_optim_LargeNeighborhoodOperators;

/** @brief Incumbent, work and final weights (C++ LargeNeighborhoodResult); release with
 *         datamunge_optim_LargeNeighborhoodResult_free(). */
typedef struct datamunge_optim_LargeNeighborhoodResult {
  datamunge_optim_NeighborhoodResult search; /**< Scored incumbent, call count and stop reason. */
  double* destroy_weights; /**< Final destroy-operator weights (destroy_operators). */
  size_t destroy_count;    /**< Their number. */
  double* repair_weights;  /**< Final repair-operator weights (repair_operators). */
  size_t repair_count;     /**< Their number. */
  size_t attempts;         /**< Operator selection and construction attempts. */
} datamunge_optim_LargeNeighborhoodResult;

/** @brief The documented defaults {1000, 42, 1, 1, 0, 1, 0, 32, 32}. */
DATAMUNGE_C_API datamunge_optim_LargeNeighborhoodOptions datamunge_optim_LargeNeighborhoodOptions_default(void);

/** @brief Releases the best state and weights of @p result, zeroing it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_optim_LargeNeighborhoodResult_free(datamunge_optim_LargeNeighborhoodResult* result);

/** @brief Destroy-and-repair search: each attempt picks a destroy and a repair operator by roulette,
 *         destroys the current state and repairs the partial; a constructed state is scored once and
 *         accepted when improving or by the Metropolis test. With reaction > 0, operator weights move
 *         toward their mean rewards (8 new best, 4 improving, 2 accepted, 1 otherwise) every
 *         reaction_interval attempts. A streak of empty_attempt_limit empty constructions ends the
 *         search with NO_MOVE.
 *  @param state_type State type.  @param initial Borrowed starting state.  @param objective Loss.
 *  @param operators Destroy and repair.  @param options Controls.
 *  @param rng Random source, or NULL for MT19937-64(options->seed).  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid large neighborhood search controls");
 *          DATAMUNGE_DOMAIN_ERROR ("Large neighborhood loss must be finite"); DATAMUNGE_OVERFLOW
 *          ("Large neighborhood attempt count exhausted"); a callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_large_neighborhood_search(
    const datamunge_optim_ObjectType* state_type, const void* initial,
    const datamunge_optim_NeighborhoodObjective* objective, const datamunge_optim_LargeNeighborhoodOperators* operators,
    const datamunge_optim_LargeNeighborhoodOptions* options, datamunge_random_Source* rng,
    datamunge_optim_LargeNeighborhoodResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_LARGE_NEIGHBORHOOD_SEARCH_H */
