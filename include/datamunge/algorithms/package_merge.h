/** @file package_merge.h
 *  @brief Package-merge optimal length-limited binary prefix-code lengths with exact 128-bit costs,
 *         work quotas and optional package/list histories.
 *
 *  Singletons are stably sorted by weight (ties keep symbol order); each level pairs neighbouring
 *  coins, merges the packages after the singletons, stably sorts and keeps the cheapest 2N - 2.
 *  Requires compiler 128-bit integers (GCC/Clang), like integer_arithmetic.h.
 *
 *  C++: datamunge/algorithms/package_merge.hpp wraps this API.
 *
 *  Reference: Larmore and Hirschberg (1990), A fast algorithm for optimal length-limited Huffman
 *  codes, J. ACM 37(3).
 */
#ifndef DATAMUNGE_ALGORITHMS_PACKAGE_MERGE_H
#define DATAMUNGE_ALGORITHMS_PACKAGE_MERGE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Buffer size for datamunge_algorithms_package_merge_cost_decimal(). */
#define DATAMUNGE_ALGORITHMS_PACKAGE_MERGE_COST_TEXT_SIZE 41

/** @brief Exact unsigned 128-bit cost as high/low words. */
typedef struct datamunge_algorithms_PackageMergeCost {
  uint64_t high; /**< Most significant 64 bits. */
  uint64_t low;  /**< Least significant 64 bits. */
} datamunge_algorithms_PackageMergeCost;

/** @brief Quotas (zero disables each; C++ defaults 1000000, 10000000, 1000000). */
typedef struct datamunge_algorithms_PackageMergeOptions {
  size_t max_symbols;       /**< Symbol count cap. */
  size_t max_member_copies; /**< Cumulative working membership copies. */
  size_t max_trace_entries; /**< Owned-history entries (traces only). */
} datamunge_algorithms_PackageMergeOptions;

/** @brief Work counters. */
typedef struct datamunge_algorithms_PackageMergeWork {
  size_t levels;                 /**< Levels (0 empty, 1 singleton). */
  size_t packages;               /**< Packages built. */
  size_t member_copies;          /**< Membership elements copied. */
  size_t selected_member_visits; /**< Selected membership increments. */
  size_t pruned_coins;           /**< Tail coins beyond 2N - 2 removed. */
} datamunge_algorithms_PackageMergeWork;

/** @brief Lengths and diagnostics. Release with datamunge_algorithms_PackageMergeRun_free(). */
typedef struct datamunge_algorithms_PackageMergeRun {
  int* lengths;                                       /**< Length per symbol (library-allocated). */
  size_t length_count;                                /**< Number of symbols. */
  datamunge_algorithms_PackageMergeCost weighted_cost; /**< Sum of weight * length. */
  int requested_max_length;                           /**< Requested cap. */
  size_t effective_levels;                            /**< min(cap, N - 1) for N >= 2, else N. */
  int actual_max_length;                              /**< Largest length (0 when empty). */
  long double kraft_sum;                              /**< Sum of 2^-length. */
  bool kraft_equality;                                /**< Exact Kraft completeness (false for N < 2). */
  datamunge_algorithms_PackageMergeWork work;         /**< Counters. */
} datamunge_algorithms_PackageMergeRun;

/** @brief One constructed singleton or package. */
typedef struct datamunge_algorithms_PackageMergeCoin {
  size_t id;                                  /**< Construction id (singletons 0..N-1). */
  datamunge_algorithms_PackageMergeCost cost; /**< Exact cost. */
  size_t* members;                            /**< Symbol occurrences. */
  size_t member_count;                        /**< Number of occurrences. */
  bool package;                               /**< Pair package. */
  size_t left;                                /**< Left child id (0 for singletons). */
  size_t right;                               /**< Right child id (0 for singletons). */
  size_t level;                               /**< Construction level. */
} datamunge_algorithms_PackageMergeCoin;

/** @brief One sorted, pruned level list. */
typedef struct datamunge_algorithms_PackageMergeLevel {
  size_t level;              /**< Zero-based level. */
  size_t* coins;             /**< Retained coin ids in cost order. */
  size_t coin_count;         /**< Number of ids. */
  size_t discarded_unpaired; /**< Unpaired previous-list coin dropped (0 or 1). */
  size_t pruned;             /**< Tail coins removed. */
} datamunge_algorithms_PackageMergeLevel;

/** @brief Weights, run and histories. Release with datamunge_algorithms_PackageMergeTrace_free(). */
typedef struct datamunge_algorithms_PackageMergeTrace {
  uint64_t* weights;                              /**< Input copy. */
  size_t weight_count;                            /**< Number of weights. */
  datamunge_algorithms_PackageMergeRun run;       /**< Lengths and diagnostics. */
  datamunge_algorithms_PackageMergeCoin* coins;   /**< Constructed coins. */
  size_t coin_count;                              /**< Number of coins. */
  datamunge_algorithms_PackageMergeLevel* levels; /**< Level lists. */
  size_t level_count;                             /**< Number of levels. */
  size_t* selected;                               /**< Final 2N - 2 cheapest coin ids. */
  size_t selected_count;                          /**< Number of selected ids. */
  size_t captured_entries;                        /**< Logical history entries. */
} datamunge_algorithms_PackageMergeTrace;

/** @brief Releases @p r's lengths and zeroes it (NULL is allowed).
 *  @param r The run. */
DATAMUNGE_C_API void datamunge_algorithms_PackageMergeRun_free(datamunge_algorithms_PackageMergeRun* r);
/** @brief Releases everything @p t owns and zeroes it (NULL is allowed).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_PackageMergeTrace_free(datamunge_algorithms_PackageMergeTrace* t);

/** @brief Decimal text of the exact cost.
 *  @param value The cost.
 *  @param out Buffer of DATAMUNGE_ALGORITHMS_PACKAGE_MERGE_COST_TEXT_SIZE characters.
 *  @return Characters written, excluding the terminator. */
DATAMUNGE_C_API size_t datamunge_algorithms_package_merge_cost_decimal(datamunge_algorithms_PackageMergeCost value,
                                                                       char* out);
/** @brief The cost rounded to double.
 *  @param value The cost.
 *  @return The nearest double. */
DATAMUNGE_C_API double datamunge_algorithms_package_merge_cost_approximation(
    datamunge_algorithms_PackageMergeCost value);

/** @brief Computes optimal lengths limited to @p max_len.
 *  @param weights Positive weights; may be NULL when count is 0.
 *  @param count Number of symbols.
 *  @param max_len Positive length cap with 2^max_len >= count.
 *  @param options Quotas (max_trace_entries ignored).
 *  @param out Receives the run; release with datamunge_algorithms_PackageMergeRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for a zero weight, nonpositive or infeasible cap;
 *          DATAMUNGE_LENGTH_ERROR for quotas or geometry; DATAMUNGE_OVERFLOW when a cost exceeds 128
 *          bits; DATAMUNGE_LOGIC_ERROR for a violated internal invariant; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_package_merge_run(const uint64_t* weights, size_t count,
                                                                        int max_len,
                                                                        datamunge_algorithms_PackageMergeOptions options,
                                                                        datamunge_algorithms_PackageMergeRun* out);

/** @brief As datamunge_algorithms_package_merge_run(), recording coins, levels and selection.
 *  @param weights Positive weights.
 *  @param count Number of symbols.
 *  @param max_len Length cap.
 *  @param options Quotas.
 *  @param out Receives the trace; release with datamunge_algorithms_PackageMergeTrace_free().
 *  @return As the run; DATAMUNGE_LENGTH_ERROR "package merge: actual trace quota". */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_package_merge_trace(
    const uint64_t* weights, size_t count, int max_len, datamunge_algorithms_PackageMergeOptions options,
    datamunge_algorithms_PackageMergeTrace* out);

/** @brief Demonstration weights {20, 17, 6, 3, 2, 2, 2, 1, 1}.
 *  @param out Receives 9 library-allocated weights; release with datamunge_free().
 *  @param count Receives 9.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_package_merge_demo_weights(uint64_t** out, size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PACKAGE_MERGE_H */
