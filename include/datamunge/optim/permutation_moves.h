/** @file permutation_moves.h
 *  @brief Feasible 2-opt and 3-opt moves for symmetric permutation tours (Croes 1958; Lin 1965).
 *
 *  Tours are permutations of size_t city identifiers with an implicit closing edge; every move
 *  keeps the city at index zero in place. Samplers draw cut positions with
 *  datamunge_random_uniform_u64() from a datamunge_random_Source.
 *
 *  C++: datamunge/optim/permutation_moves.hpp wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_PERMUTATION_MOVES_H
#define DATAMUNGE_OPTIM_PERMUTATION_MOVES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Half-open reversal [first, last) of one segment in a symmetric cycle. */
typedef struct datamunge_optim_TwoOptMove {
  size_t first; /**< First index of the reversed segment, greater than zero. */
  size_t last;  /**< Index after the reversed segment, at most the tour size. */
} datamunge_optim_TwoOptMove;

/** @brief Reconnection rule of two adjacent interior segments after three cuts. */
typedef enum datamunge_optim_ThreeOptPattern {
  DATAMUNGE_OPTIM_THREE_OPT_REVERSE_BOTH = 0,   /**< Reverse each segment in place. */
  DATAMUNGE_OPTIM_THREE_OPT_EXCHANGE = 1,       /**< Exchange the two segments. */
  DATAMUNGE_OPTIM_THREE_OPT_EXCHANGE_FIRST = 2, /**< Reverse the first segment and exchange. */
  DATAMUNGE_OPTIM_THREE_OPT_EXCHANGE_SECOND = 3 /**< Reverse the second segment and exchange. */
} datamunge_optim_ThreeOptPattern;

/** @brief Three nonadjacent cuts and one reconnection. */
typedef struct datamunge_optim_ThreeOptMove {
  size_t first;  /**< Lower boundary of the first segment. */
  size_t middle; /**< Boundary shared by the two segments. */
  size_t last;   /**< Upper boundary of the second segment. */
  int pattern;   /**< A datamunge_optim_ThreeOptPattern value (others are rejected when applied). */
} datamunge_optim_ThreeOptMove;

/** @brief Samples two nonadjacent cut edges uniformly in a cycle of @p size positions.
 *
 *  Draws cut pairs from {1..size} until they are feasible.
 *  @param found Receives 1, or 0 (no draws) when size < 4.
 *  @param out Receives the move when found.
 *  @return DATAMUNGE_OK or the source's status. */
DATAMUNGE_C_API datamunge_status datamunge_optim_sample_two_opt(size_t size, datamunge_random_Source* source,
                                                                int* found, datamunge_optim_TwoOptMove* out);

/** @brief Reverses tour[first, last).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("2-opt requires two nonadjacent edges";
 *          the tour is then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_apply_two_opt(size_t* tour, size_t size,
                                                               datamunge_optim_TwoOptMove move);

/** @brief Samples three pairwise nonadjacent cuts and one of the four reconnections.
 *
 *  Draws sorted cut triples from {1..size} until feasible, then the pattern from {0..3}.
 *  @param found Receives 1, or 0 (no draws) when size < 6.
 *  @param out Receives the move when found.
 *  @return DATAMUNGE_OK or the source's status. */
DATAMUNGE_C_API datamunge_status datamunge_optim_sample_three_opt(size_t size, datamunge_random_Source* source,
                                                                  int* found, datamunge_optim_ThreeOptMove* out);

/** @brief Applies one reconnection to the segments [first, middle) and [middle, last).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("3-opt requires three pairwise nonadjacent
 *          edges", "Unknown 3-opt reconnection"; the tour is then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_apply_three_opt(size_t* tour, size_t size,
                                                                 datamunge_optim_ThreeOptMove move);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_PERMUTATION_MOVES_H */
