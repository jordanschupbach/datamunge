/** @file branch_and_bound.h
 *  @brief Exact 0/1 knapsack by depth-first branch and bound with exact rational LP bounds, an
 *         optional node-by-node record, and a random instance generator.
 *
 *  C++: datamunge/algorithms/branch_and_bound.hpp wraps this API
 *  (datamunge::algorithms::knapsack_branch_and_bound, knapsack_branch_and_bound_trace,
 *  knapsack_random_instances).
 *
 *  Items with nonpositive value are ignored; the rest are ordered by exact descending density
 *  (zero-weight items first, original index breaking ties) and explored take-first.
 *
 *  Reference: P. J. Kolesar (1967), A branch and bound algorithm for the knapsack problem,
 *  doi:10.1287/mnsc.13.9.723.
 */
#ifndef DATAMUNGE_ALGORITHMS_BRANCH_AND_BOUND_H
#define DATAMUNGE_ALGORITHMS_BRANCH_AND_BOUND_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Index value meaning "none" (SIZE_MAX). */
#define DATAMUNGE_ALGORITHMS_KNAPSACK_NO_INDEX ((size_t)-1)

/** @brief Optimal value, selection and node count. Release with datamunge_algorithms_KnapsackResult_free(). */
typedef struct datamunge_algorithms_KnapsackResult {
  int value;                /**< Maximum feasible value. */
  int* chosen;              /**< 0/1 per original item (library-allocated). */
  size_t chosen_count;      /**< Number of original items. */
  long long nodes_explored; /**< DFS node entries (0 for empty input). */
} datamunge_algorithms_KnapsackResult;

/** @brief Exact components of the fractional (LP) bound at a node. */
typedef struct datamunge_algorithms_KnapsackBound {
  int64_t whole_value;          /**< Current value plus whole remaining items in density order. */
  int64_t fractional_numerator; /**< Value of the fractional item times the remaining room (0 if none). */
  int fractional_denominator;   /**< Weight of the fractional item (1 if none). */
  size_t fractional_item;       /**< Original index of the fractional item, or DATAMUNGE_ALGORITHMS_KNAPSACK_NO_INDEX. */
  int64_t integer_upper;        /**< Floor of the LP bound. */
  double relaxation_value;      /**< Rounded LP value (display only). */
} datamunge_algorithms_KnapsackBound;

/** @brief What happened at a node. */
typedef enum datamunge_algorithms_KnapsackNodeState {
  DATAMUNGE_ALGORITHMS_KNAPSACK_BRANCH = 0, /**< Bound beats the incumbent; take, then skip, the next item. */
  DATAMUNGE_ALGORITHMS_KNAPSACK_PRUNED = 1, /**< Bound cannot beat the incumbent. */
  DATAMUNGE_ALGORITHMS_KNAPSACK_LEAF = 2    /**< All items decided. */
} datamunge_algorithms_KnapsackNodeState;

/** @brief One visited DFS node. */
typedef struct datamunge_algorithms_KnapsackNode {
  size_t parent;          /**< Parent node index, or DATAMUNGE_ALGORITHMS_KNAPSACK_NO_INDEX for the root. */
  size_t item_index;      /**< Original item decided by the incoming edge (NO_INDEX for the root). */
  bool took_item;         /**< Whether the incoming edge took the item. */
  size_t level;           /**< Decisions already fixed. */
  int weight;             /**< Total weight on entry. */
  int value;              /**< Total value on entry. */
  datamunge_algorithms_KnapsackBound bound; /**< LP bound at the node. */
  int incumbent_before;   /**< Best value before this node. */
  int incumbent_after;    /**< Best value after this node's own update. */
  datamunge_algorithms_KnapsackNodeState state; /**< Branch, pruned or leaf. */
} datamunge_algorithms_KnapsackNode;

/** @brief Result plus item order, nodes and counters. Release with datamunge_algorithms_KnapsackTrace_free(). */
typedef struct datamunge_algorithms_KnapsackTrace {
  datamunge_algorithms_KnapsackResult result; /**< Same result as the unrecorded solver. */
  size_t original_size;                        /**< Number of input items. */
  size_t* item_order;                          /**< Positive-value original indices in density order. */
  size_t item_order_count;                     /**< Number of entries in item_order. */
  datamunge_algorithms_KnapsackNode* nodes;    /**< Visited nodes in DFS entry order. */
  size_t node_count;                           /**< Number of nodes. */
  long long bound_prunes;                      /**< Pruned nodes. */
  long long infeasible_takes;                  /**< Take branches blocked by capacity. */
  long long leaves;                            /**< Leaf nodes. */
} datamunge_algorithms_KnapsackTrace;

/** @brief A knapsack instance. Release an array of them with datamunge_algorithms_knapsack_instances_free(). */
typedef struct datamunge_algorithms_KnapsackInstance {
  int* values;  /**< Item values (library-allocated). */
  int* weights; /**< Item weights (library-allocated). */
  size_t size;  /**< Number of items. */
  int capacity; /**< Capacity. */
} datamunge_algorithms_KnapsackInstance;

/** @brief Solves a 0/1 knapsack exactly.
 *  @param values Item values (nonpositive values are never chosen).
 *  @param value_count Number of values.
 *  @param weights Nonnegative item weights.
 *  @param weight_count Number of weights (must equal value_count).
 *  @param capacity Nonnegative capacity.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("knapsack: mismatched lengths or negative
 *          capacity", "knapsack: negative weight"); DATAMUNGE_OVERFLOW if the optimum exceeds int,
 *          a bound exceeds int64 or the node count exceeds long long; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_knapsack_branch_and_bound(
    const int* values, size_t value_count, const int* weights, size_t weight_count, int capacity,
    datamunge_algorithms_KnapsackResult* out);

/** @brief The same solver, recording every node.
 *  @param values Item values.
 *  @param value_count Number of values.
 *  @param weights Item weights.
 *  @param weight_count Number of weights.
 *  @param capacity Nonnegative capacity.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_knapsack_branch_and_bound(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_knapsack_branch_and_bound_trace(
    const int* values, size_t value_count, const int* weights, size_t weight_count, int capacity,
    datamunge_algorithms_KnapsackTrace* out);

/** @brief Releases the selection and zeroes the result (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_KnapsackResult_free(datamunge_algorithms_KnapsackResult* result);

/** @brief Releases the members of a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_KnapsackTrace_free(datamunge_algorithms_KnapsackTrace* trace);

/** @brief Random instances with values in [1, max_value], weights in [1, max_weight] and capacity
 *         size * capacity_per_item, drawn from MT19937 (32-bit) seeded with @p seed.
 *  @param sizes Item count per instance.
 *  @param count Number of instances.
 *  @param capacity_per_item Nonnegative capacity multiplier.
 *  @param seed Engine seed.
 *  @param max_value Positive maximum value.
 *  @param max_weight Positive maximum weight.
 *  @param out Receives @p count instances (library-allocated; release with
 *             datamunge_algorithms_knapsack_instances_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for invalid ranges; DATAMUNGE_OVERFLOW if a
 *          capacity exceeds int; DATAMUNGE_LENGTH_ERROR if a size exceeds PTRDIFF_MAX / sizeof(int)
 *          (the C++ vector limit); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_knapsack_random_instances(const size_t* sizes, size_t count,
                                                                                int capacity_per_item, uint32_t seed,
                                                                                int max_value, int max_weight,
                                                                                datamunge_algorithms_KnapsackInstance** out);

/** @brief Releases an instance array (NULL is ignored).
 *  @param instances The instances.
 *  @param count Number of instances. */
DATAMUNGE_C_API void datamunge_algorithms_knapsack_instances_free(datamunge_algorithms_KnapsackInstance* instances,
                                                                  size_t count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BRANCH_AND_BOUND_H */
