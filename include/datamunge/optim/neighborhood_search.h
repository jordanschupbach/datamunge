/** @file neighborhood_search.h
 *  @brief Budgeted single-trajectory search over discrete neighborhoods of type-erased states,
 *         and the state / move interface shared by the neighborhood-search family (tabu search,
 *         variable-neighborhood search, large-neighborhood search, discrete replica exchange).
 *
 *  States are opaque objects described by a datamunge_optim_ObjectType (object_type.h); each
 *  lives in its own library allocation and the searches exchange object pointers instead of
 *  moving states. The initial state is borrowed and copied. Moves reach the searches in two
 *  ways:
 *  - a datamunge_optim_NeighborhoodProposal constructs at most one move of its own move type
 *    into storage owned by the search (which destroys it), then applies it to a state copy;
 *  - a datamunge_optim_NeighborhoodScan opens an ordered, possibly lazy sequence of moves and
 *    lends them one at a time (the C++ wrapper keeps the range object alive in the cursor).
 *
 *  The random stream is the caller's datamunge_random_Source, or MT19937-64 seeded with the
 *  options' seed when NULL; callbacks receive the same source. Annealing acceptance compares
 *  datamunge_random_uniform01() with the Metropolis ratio (the C++ code used
 *  std::uniform_real_distribution before the C port).
 *
 *  C++: datamunge/optim/neighborhood_search.hpp (neighborhood_search) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_NEIGHBORHOOD_SEARCH_H
#define DATAMUNGE_OPTIM_NEIGHBORHOOD_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/object_type.h>
#include <datamunge/random/random.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Acceptance rules for discrete neighborhood search (C++ NeighborhoodAcceptance). */
typedef enum datamunge_optim_NeighborhoodAcceptance {
  DATAMUNGE_OPTIM_NEIGHBORHOOD_IMPROVING = 0,       /**< Accept strictly improving moves. */
  DATAMUNGE_OPTIM_NEIGHBORHOOD_ANNEALING = 1,       /**< Metropolis acceptance with geometric cooling. */
  DATAMUNGE_OPTIM_NEIGHBORHOOD_THRESHOLD = 2,       /**< Losses within a decreasing threshold of the current loss. */
  DATAMUNGE_OPTIM_NEIGHBORHOOD_RECORD = 3,          /**< Losses within a fixed tolerance of the best loss. */
  DATAMUNGE_OPTIM_NEIGHBORHOOD_DELUGE = 4,          /**< Losses at or below a linearly decreasing level. */
  DATAMUNGE_OPTIM_NEIGHBORHOOD_EXTENDED_DELUGE = 5, /**< Improvements or losses under a level scheduled to a target. */
  DATAMUNGE_OPTIM_NEIGHBORHOOD_LATE = 6             /**< Non-worsening moves or moves below an older loss. */
} datamunge_optim_NeighborhoodAcceptance;

/** @brief Reason a discrete search stops (C++ NeighborhoodStop). */
typedef enum datamunge_optim_NeighborhoodStop {
  DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET = 0, /**< The objective-call budget was exhausted. */
  DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE = 1 /**< No proposal, admissible move or improvement remained. */
} datamunge_optim_NeighborhoodStop;

/** @brief Controls of datamunge_optim_neighborhood_search() (C++ NeighborhoodSearchOptions). */
typedef struct datamunge_optim_NeighborhoodSearchOptions {
  size_t evaluations; /**< Positive objective-call cap, including initialization. Default 1000. */
  uint64_t seed;      /**< Seed of the default stream. Default 42. */
  datamunge_optim_NeighborhoodAcceptance acceptance; /**< Acceptance rule. Default improving. */
  double initial_temperature; /**< Positive initial Metropolis temperature. Default 1. */
  double cooling;             /**< Temperature or threshold factor in (0, 1]. Default 0.99. */
  double tolerance;           /**< Nonnegative initial threshold or record tolerance. Default 0. */
  double initial_level;       /**< Initial classical deluge level. Default 0. */
  double target_level;        /**< Extended deluge target (at most the start loss). Default 0. */
  double rain_speed;          /**< Nonnegative level reduction per proposal. Default 0.01. */
  size_t history_length;      /**< Positive late-acceptance window. Default 16. */
} datamunge_optim_NeighborhoodSearchOptions;

/** @brief Owned search summary (C++ NeighborhoodResult); release with datamunge_optim_NeighborhoodResult_free(). */
typedef struct datamunge_optim_NeighborhoodResult {
  void* best;         /**< Earliest state having the lowest observed loss. */
  double value;       /**< Its loss. */
  size_t evaluations; /**< Score calls, including the start and duplicates. */
  size_t accepted;    /**< Accepted moves. */
  datamunge_optim_NeighborhoodStop stop; /**< Stop reason. */
  datamunge_optim_ObjectType type;       /**< The state type (used to destroy best). */
} datamunge_optim_NeighborhoodResult;

/** @brief The objective shared by the family. */
typedef struct datamunge_optim_NeighborhoodObjective {
  /** @brief Writes the loss (lower is better) of @p state; nonfinite losses are rejected by the search. */
  datamunge_status (*score)(void* user, const void* state, double* loss);
  void* user; /**< Passed to score. */
} datamunge_optim_NeighborhoodObjective;

/** @brief Moves generated one at a time (proposals, shakes and perturbations). */
typedef struct datamunge_optim_NeighborhoodProposal {
  datamunge_optim_ObjectType move; /**< The move type; the search owns the storage. */
  /** @brief Constructs a move for @p state into raw storage @p move and sets *has_move to 1, or sets
   *         *has_move to 0 and constructs nothing. @p index is the neighborhood index where the
   *         search has one (variable-neighborhood shaking), else 0. */
  datamunge_status (*propose)(void* user, const void* state, size_t index, datamunge_random_Source* rng, void* move,
                              int* has_move);
  /** @brief Applies @p move to @p state in place (the move is the search's and may be modified). */
  datamunge_status (*apply)(void* user, void* state, const void* move);
  void* user; /**< Passed to the callbacks. */
} datamunge_optim_NeighborhoodProposal;

/** @brief An ordered, possibly lazy sequence of lent moves (tabu and descent scans). */
typedef struct datamunge_optim_NeighborhoodScan {
  /** @brief Opens the moves of @p state (neighborhood @p index, 0 where the search has no index) and writes
   *         a cursor; on failure no cursor is open. */
  datamunge_status (*open)(void* user, const void* state, size_t index, datamunge_random_Source* rng, void** cursor);
  /** @brief Advances the cursor (the first call yields the first move) and writes the current move, or NULL
   *         at the end. The move stays valid until the next call on the cursor or its close. */
  datamunge_status (*next)(void* user, void* cursor, const void** move);
  /** @brief Closes a cursor (always called once for each opened cursor). */
  void (*close)(void* user, void* cursor);
  /** @brief Applies a lent move to @p state in place. */
  datamunge_status (*apply)(void* user, void* state, const void* move);
  void* user; /**< Passed to the callbacks. */
} datamunge_optim_NeighborhoodScan;

/** @brief The documented defaults {1000, 42, improving, 1, 0.99, 0, 0, 0, 0.01, 16}. */
DATAMUNGE_C_API datamunge_optim_NeighborhoodSearchOptions datamunge_optim_NeighborhoodSearchOptions_default(void);

/** @brief Destroys and releases the best state of @p result, zeroing it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_optim_NeighborhoodResult_free(datamunge_optim_NeighborhoodResult* result);

/** @brief Validates the budget and the selected rule's controls.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Neighborhood budget must be positive",
 *          "Invalid neighborhood acceptance controls", also for an unknown rule). */
DATAMUNGE_C_API datamunge_status
datamunge_optim_neighborhood_validate(const datamunge_optim_NeighborhoodSearchOptions* options);

/** @brief Minimizes a discrete objective with proposed moves. The initial state is scored once; each
 *         proposal is applied to a copy of the current state and scored once; an empty proposal ends
 *         the search with NO_MOVE.
 *  @param state_type State type.  @param initial Borrowed starting state.  @param objective Loss.
 *  @param proposal Move generator and applicator (index 0).  @param options Controls.
 *  @param rng Random source, or NULL for MT19937-64(options->seed).  @param out Receives the result.
 *  @return DATAMUNGE_OK; the errors of datamunge_optim_neighborhood_validate();
 *          DATAMUNGE_INVALID_ARGUMENT ("Extended deluge target must not exceed the initial loss");
 *          DATAMUNGE_DOMAIN_ERROR ("Neighborhood loss must be finite"); a callback's status;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_neighborhood_search(
    const datamunge_optim_ObjectType* state_type, const void* initial,
    const datamunge_optim_NeighborhoodObjective* objective, const datamunge_optim_NeighborhoodProposal* proposal,
    const datamunge_optim_NeighborhoodSearchOptions* options, datamunge_random_Source* rng,
    datamunge_optim_NeighborhoodResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_NEIGHBORHOOD_SEARCH_H */
