/** @file tabu_search.h
 *  @brief Budgeted discrete tabu search over type-erased states with aspiration by best observed
 *         loss, and reactive tabu search (learned tenure and random escapes on recurrence).
 *
 *  States and scanned moves follow the neighborhood-search interface of neighborhood_search.h
 *  (the scan is opened with index 0). Tabu keys are objects of two types: the forward key of a
 *  move is compared with the remembered inverse keys of accepted moves. The random stream is the
 *  caller's datamunge_random_Source, or MT19937-64 seeded with the options' seed when NULL;
 *  escape selection draws datamunge_random_uniform_u64() (the C++ code used
 *  std::uniform_int_distribution before the C port).
 *
 *  C++: datamunge/optim/tabu_search.hpp (tabu_search, reactive_tabu_search) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_TABU_SEARCH_H
#define DATAMUNGE_OPTIM_TABU_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/neighborhood_search.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Work cap, seed and tenure (C++ TabuOptions). */
typedef struct datamunge_optim_TabuOptions {
  size_t evaluations; /**< Positive objective-call cap, including initialization. Default 1000. */
  uint64_t seed;      /**< Seed of the default stream. Default 42. */
  size_t tenure;      /**< Accepted moves an inverse key stays tabu; zero disables memory. Default 5. */
} datamunge_optim_TabuOptions;

/** @brief Reactive tenure bounds and recurrence settings (C++ ReactiveTabuOptions). */
typedef struct datamunge_optim_ReactiveTabuOptions {
  datamunge_optim_TabuOptions tabu; /**< Budget, seed and initial tenure. */
  size_t minimum_tenure;            /**< Lower bound of the learned tenure. Default 1. */
  size_t maximum_tenure;            /**< Upper bound and maximum remembered keys. Default 20. */
  size_t quiet_period;              /**< Accepted moves without a revisit before decreasing tenure. Default 10. */
  size_t repeats_before_escape;     /**< Positive revisits of one state before an escape. Default 3. */
} datamunge_optim_ReactiveTabuOptions;

/** @brief Forward and inverse tabu keys of moves. */
typedef struct datamunge_optim_TabuKeys {
  datamunge_optim_ObjectType forward; /**< Forward key type (compared with remembered keys). */
  datamunge_optim_ObjectType inverse; /**< Inverse key type (remembered for accepted moves). */
  /** @brief Constructs the forward and inverse keys of @p move at @p state into raw storage; on failure
   *         constructs neither. */
  datamunge_status (*keys)(void* user, const void* state, const void* move, void* forward, void* inverse);
  /** @brief Writes whether remembered inverse key @p remembered equals forward key @p forward. */
  datamunge_status (*equal)(void* user, const void* remembered, const void* forward, int* out);
  void* user; /**< Passed to the callbacks. */
} datamunge_optim_TabuKeys;

/** @brief Hashable state identity for reactive tabu search. */
typedef struct datamunge_optim_TabuStateKey {
  datamunge_optim_ObjectType type; /**< Identifier type. */
  /** @brief Constructs the identifier of @p state in raw storage @p id; on failure constructs nothing. */
  datamunge_status (*key)(void* user, const void* state, void* id);
  /** @brief Writes the hash of an identifier (equal identifiers must hash equally). */
  datamunge_status (*hash)(void* user, const void* id, uint64_t* out);
  /** @brief Writes whether two identifiers are equal. */
  datamunge_status (*equal)(void* user, const void* a, const void* b, int* out);
  void* user; /**< Passed to the callbacks. */
} datamunge_optim_TabuStateKey;

/** @brief The documented defaults {1000, 42, 5}. */
DATAMUNGE_C_API datamunge_optim_TabuOptions datamunge_optim_TabuOptions_default(void);
/** @brief The documented defaults {{1000, 42, 5}, 1, 20, 10, 3}. */
DATAMUNGE_C_API datamunge_optim_ReactiveTabuOptions datamunge_optim_ReactiveTabuOptions_default(void);

/** @brief Tabu search: scores the start, then each scanned neighbor (through the budget), and moves to
 *         the lowest-loss admissible candidate in scan order; a move whose forward key equals one of
 *         the last `tenure` remembered inverse keys is admissible only if it strictly improves the best
 *         observed loss. Stops with NO_MOVE when a full scan has no admissible move.
 *  @param state_type State type.  @param initial Borrowed starting state.  @param objective Loss.
 *  @param scan Ordered neighborhood (index 0).  @param keys Tabu keys.  @param options Controls.
 *  @param rng Random source, or NULL for MT19937-64(options->seed).  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Tabu search budget must be positive");
 *          DATAMUNGE_DOMAIN_ERROR ("Tabu search loss must be finite"); a callback's status;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_tabu_search(
    const datamunge_optim_ObjectType* state_type, const void* initial,
    const datamunge_optim_NeighborhoodObjective* objective, const datamunge_optim_NeighborhoodScan* scan,
    const datamunge_optim_TabuKeys* keys, const datamunge_optim_TabuOptions* options, datamunge_random_Source* rng,
    datamunge_optim_NeighborhoodResult* out);

/** @brief Reactive tabu search: before each scan the current state's identifier is looked up; a revisit
 *         raises the tenure (by max(1, tenure / 10), up to the maximum), updates the moving average of
 *         cycle lengths and, after repeats_before_escape revisits, starts a random walk of that rounded
 *         length during which one scanned candidate is chosen uniformly; a quiet period lowers the tenure
 *         by one. Up to maximum_tenure inverse keys are remembered. Otherwise as datamunge_optim_tabu_search().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid reactive tabu controls", then the errors of
 *          datamunge_optim_tabu_search()); a callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_reactive_tabu_search(
    const datamunge_optim_ObjectType* state_type, const void* initial,
    const datamunge_optim_NeighborhoodObjective* objective, const datamunge_optim_NeighborhoodScan* scan,
    const datamunge_optim_TabuKeys* keys, const datamunge_optim_TabuStateKey* state_key,
    const datamunge_optim_ReactiveTabuOptions* options, datamunge_random_Source* rng,
    datamunge_optim_NeighborhoodResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_TABU_SEARCH_H */
