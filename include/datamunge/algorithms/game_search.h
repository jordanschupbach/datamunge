/** @file game_search.h
 *  @brief Two-player zero-sum game-tree search: minimax, alpha-beta pruning, move ordering,
 *         random and tic-tac-toe trees, and the Knuth-Moore and Pearl leaf-count formulas.
 *
 *  A tree is an array of nodes with the root at index 0; the children of a node occupy
 *  child_count consecutive slots starting at first_child. A node is a leaf when its leaf flag
 *  is set or it has no children (children of a flagged leaf are kept but never searched).
 *  Levels alternate between the maximizing and the minimizing player.
 *
 *  C++: datamunge/algorithms/game_search.hpp wraps this API.
 *
 *  References: Knuth and Moore (1975), An analysis of alpha-beta pruning, Artif. Intell. 6;
 *  Pearl (1982), The solution for the branching factor of the alpha-beta pruning algorithm, CACM 25(8).
 */
#ifndef DATAMUNGE_ALGORITHMS_GAME_SEARCH_H
#define DATAMUNGE_ALGORITHMS_GAME_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One node. */
typedef struct datamunge_algorithms_GameNode {
  bool leaf;          /**< Terminal/evaluated position. */
  double value;       /**< Leaf value (ignored for internal nodes). */
  size_t first_child; /**< Index of the first child. */
  size_t child_count; /**< Number of children. */
} datamunge_algorithms_GameNode;

/** @brief A tree rooted at nodes[0]. Release library-built trees with datamunge_algorithms_GameTree_free(). */
typedef struct datamunge_algorithms_GameTree {
  datamunge_algorithms_GameNode* nodes; /**< Nodes; children contiguous. */
  size_t count;                         /**< Number of nodes (at least 1). */
} datamunge_algorithms_GameTree;

/** @brief Search outcome. */
typedef struct datamunge_algorithms_GameResult {
  double value;               /**< Minimax value of the root. */
  long long leaves_evaluated; /**< Leaves evaluated. */
  long long nodes_visited;    /**< Nodes entered. */
  long long cutoffs;          /**< Early stops (alpha >= beta). */
  int best_child;             /**< First root child achieving value (-1 at a leaf or outside the window). */
} datamunge_algorithms_GameResult;

/** @brief Child order for datamunge_algorithms_order_moves(). */
typedef enum datamunge_algorithms_MoveOrder {
  DATAMUNGE_ALGORITHMS_MOVE_ORDER_BEST_FIRST = 0, /**< Mover's best child first. */
  DATAMUNGE_ALGORITHMS_MOVE_ORDER_WORST_FIRST = 1 /**< Mover's worst child first. */
} datamunge_algorithms_MoveOrder;

/** @brief Releases the nodes of @p tree and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GameTree_free(datamunge_algorithms_GameTree* tree);

/** @brief Plain minimax.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an empty tree. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_minimax(const datamunge_algorithms_GameTree* tree,
                                                              bool maximizing, datamunge_algorithms_GameResult* out);

/** @brief Alpha-beta from the window (alpha, beta); pass -INFINITY and INFINITY for a full search.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an empty tree. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_alpha_beta(const datamunge_algorithms_GameTree* tree,
                                                                 bool maximizing, double alpha, double beta,
                                                                 datamunge_algorithms_GameResult* out);

/** @brief Complete tree with @p branching children per internal node and Uniform(0,1) leaves at
 *         depth @p depth, drawn in depth-first order with datamunge_random_uniform() over MT19937-64(seed).
 *  @return DATAMUNGE_INVALID_ARGUMENT for a negative depth or branching below 1; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_random_game_tree(int depth, int branching, uint64_t seed,
                                                                       datamunge_algorithms_GameTree* out);

/** @brief Copy of @p tree with every searched node's children stably sorted by minimax value.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an empty tree; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_order_moves(const datamunge_algorithms_GameTree* tree,
                                                                  bool maximizing,
                                                                  datamunge_algorithms_MoveOrder order,
                                                                  datamunge_algorithms_GameTree* out);

/** @brief Knuth-Moore minimal tree leaves b^ceil(d/2) + b^floor(d/2) - 1 (wraps like two's complement on overflow).
 *  @return DATAMUNGE_INVALID_ARGUMENT for branching below 1 or a negative depth. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_minimal_tree_leaves(int branching, int depth, long long* out);

/** @brief Pearl's branching factor xi / (1 - xi), xi the root of x^b + x - 1 on [0, 1].
 *  @return DATAMUNGE_INVALID_ARGUMENT for branching below 1. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_alpha_beta_branching_factor(int branching, double* out);

/** @brief Winner of a 9-character board ('X', 'O' or '.').
 *  @return DATAMUNGE_INVALID_ARGUMENT for a malformed board. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tictactoe_winner(datamunge_text board, char* out);
/** @brief Whether X is to move (equal move counts).
 *  @return DATAMUNGE_INVALID_ARGUMENT for a malformed board. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tictactoe_x_to_move(datamunge_text board, bool* out);
/** @brief Full game tree below @p board (X maximizes; leaves +1, -1 or 0).
 *  @return DATAMUNGE_INVALID_ARGUMENT for a malformed board or impossible move counts; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tictactoe_game_tree(datamunge_text board,
                                                                          datamunge_algorithms_GameTree* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GAME_SEARCH_H */
